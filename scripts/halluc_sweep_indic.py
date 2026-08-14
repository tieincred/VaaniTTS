#!/usr/bin/env python3
"""Measure runaway/truncation rates on a finetuned VoxCPM checkpoint.

Same experiment as the Spanish javier sweep, run directly against the model
instead of through PR-TTS-Service: generate one sentence many times, look at the
duration distribution, and split the outliers into the two failure modes that
need different fixes.

  * SILENT runaway — the line is spoken, then near-silence to the cap. Trimmable.
  * BABBLE         — loud speech-like audio all the way to the cap. Not trimmable;
                     the generation has to be thrown away and redone.

On the Spanish speaker 90 of 97 over-long clips were babble, so the split is the
thing that decides what to build. This reports it per clip.

IMPORTANT — VoxCPM already guards itself. `VoxCPM.generate()` defaults to
`retry_badcase=True`, which caps generation at
`text_tokens * retry_badcase_ratio_threshold (6.0) + 10` frames and regenerates
up to 3 times when a take hits that ratio. So:

    --retry_badcase off   (default here)  -> the RAW model failure rate
    --retry_badcase on                    -> what a caller actually sees

Run both to see how much the built-in guard is already covering. Note the
nanovllm engine PR-TTS-Service serves with does NOT have this guard, which is
why the service needed its own.

Usage:

  # all 12 languages, 4 shortest sentences each, 1000 runs -> 48,000 generations
  python scripts/halluc_sweep_indic.py \
      --ckpt_dir /workspace/complete-trainingv1/step_1160000 --trim off

  python scripts/halluc_sweep_indic.py \
      --ckpt_dir /workspace/complete-trainingv1/step_1160000 --trim on

Both durations are measured on every clip either way, so a single run already
tells you what trimming changes; --trim decides which version is written to disk
and which drives the outlier counts. Run both when you want the saved wavs from
each to A/B by ear.

Sentences default to the SHORTEST four per language: short lines are where the
runaways showed up on the Spanish speaker.

Sizing: 48,000 generations is roughly 20 hours single-worker. `--workers N`
runs N processes that each hold their own model copy and take ONE generation at
a time off a shared queue, which is close to linear because batch-1 decoding
leaves an L40 mostly idle. The checkpoint is ~8.6 GB of weights, so 2-3 workers
fit in 46 GB; watch nvidia-smi before going higher.

Results print per sentence as they complete and summary.json is rewritten each
time, so stopping early still leaves usable data.

NOTE: workers are for throughput, not fidelity. Each generation still runs
alone — this measures the MODEL. The batched continuous-batching regime that
PR-TTS-Service serves under (nanovllm, batch 20) is a different animal, and the
Spanish failures were only ever observed there.
"""

import argparse
import heapq
import json
import multiprocessing as mp
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

from voxcpm.core import VoxCPM

# Same voices and sentences the other generation scripts use.
from generate_multilingual_samples import SENTENCES
from generate_voice_clone import VOICE_MAP, _lookup_transcript, _resolve_ref

# The same trimmer the gradio app runs, so what this reports is what you would
# hear there: scripts/trim_silence.py, cut at the first gap > max_gap.
from trim_silence import trim_bounds

# Budget rule, matching app/utils/voxcpm/duration_prior.py in PR-TTS-Service.
# The per-language ms/char is not known up front for a new checkpoint, so it is
# fitted from this run's own median rather than assumed.
SLOPE = 1.6
CONST_SEC = 2.5
MIN_RATIO = 0.5


def analyse(audio: np.ndarray, sr: int):
    """(voiced_fraction, longest_silence_gap_s, trailing_silence_s).

    Same 20 ms RMS blocks and 30 dB-below-the-loudest rule as the service's
    silence guard, so the verdicts here line up with what it would do.
    """
    hop = max(1, int(sr * 0.02))
    n = len(audio) // hop
    if n < 2:
        return 0.0, 0.0, 0.0
    blocks = audio[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((blocks ** 2).mean(axis=1)) + 1e-12)
    thr = max(float(np.sort(db)[::-1][min(4, n - 1)]) - 30.0, -55.0)
    voiced = db > thr

    longest, run = 0, 0
    for v in voiced:
        run = 0 if v else run + 1
        longest = max(longest, run)
    trailing = 0
    for v in voiced[::-1]:
        if v:
            break
        trailing += 1
    return float(voiced.mean()), longest * 0.02, trailing * 0.02


def histogram(durs, bin_w=1.0):
    n = len(durs)
    nbins = int(max(durs) // bin_w) + 1
    counts = [0] * nbins
    for d in durs:
        counts[min(int(d // bin_w), nbins - 1)] += 1
    print("  duration distribution:")
    for b in range(nbins):
        c = counts[b]
        pct = 100 * c / n
        print(f"    {b * bin_w:4.0f}-{(b + 1) * bin_w:>3.0f}s | {c:6d} ({pct:5.1f}%) {'#' * int(round(pct / 2))}")


def voice_for(lang):
    entry = VOICE_MAP.get(lang)
    if not entry:
        raise SystemExit(f"No VOICE_MAP entry for '{lang}'")
    audio = _resolve_ref(entry["prompt_audio"])
    text = entry.get("prompt_text") or _lookup_transcript(audio)
    if not audio.exists():
        raise SystemExit(f"Reference wav missing: {audio}")
    return audio, text


# --------------------------------------------------------------------------
# Worker pool. One job = one generation; each worker holds its own model copy
# and processes jobs strictly one at a time, so a clip is never produced under
# in-process concurrency that could change the model's behaviour.
# --------------------------------------------------------------------------

def _worker(rank, cfg, jobs, results):
    """Load the model once, then drain the job queue."""
    try:
        model = VoxCPM.from_pretrained(hf_model_id=cfg["ckpt_dir"], load_denoiser=False, optimize=True)
    except Exception as e:
        results.put(("FATAL", rank, repr(e)))
        return
    sr = model.tts_model.sample_rate
    trim_args = Namespace(max_gap=cfg["trim_max_gap"], pad=cfg["trim_pad"], drop_db=30.0, min_seg=0.10)
    results.put(("READY", rank, sr))

    while True:
        job = jobs.get()
        if job is None:                      # poison pill: one per worker
            break
        tag, text, prompt_audio, prompt_text, run = job
        try:
            audio = model.generate(
                text=text,
                prompt_wav_path=prompt_audio,
                prompt_text=prompt_text,
                cfg_value=cfg["cfg_value"],
                inference_timesteps=cfg["inference_timesteps"],
                max_len=cfg["max_len"],
                normalize=cfg["normalize"],
                denoise=False,
                retry_badcase=cfg["retry_badcase"],
            )
        except Exception as e:
            results.put(("ERROR", tag, run, repr(e)))
            continue

        bounds = trim_bounds(audio, sr, trim_args)
        trimmed = audio[int(bounds[0] * sr): int(bounds[1] * sr)] if bounds else audio
        vf, gap, trail = analyse(audio, sr)   # always judge the RAW clip
        keep = trimmed if cfg["trim_on"] else audio
        results.put(("OK", tag, run, len(audio) / sr, len(trimmed) / sr, vf, gap, trail,
                     np.asarray(keep, dtype=np.float32)))


class Collector:
    """Per-sentence accumulator: keeps only the extremes, discards the rest.

    Clips arrive interleaved from every worker, so the top-N cannot be decided
    until a sentence is done. Holding two small heaps keeps memory flat instead
    of buffering 1000 waveforms per sentence.
    """

    def __init__(self, top_long, top_short):
        self.top_long, self.top_short = top_long, top_short
        self.longest, self.shortest, self.rows = [], [], []

    def add(self, run, raw, trim, vf, gap, trail, audio, key):
        self.rows.append({"run": run, "raw": raw, "trim": trim,
                          "voiced": vf, "gap": gap, "trail": trail})
        heapq.heappush(self.longest, (key, run, audio))
        if len(self.longest) > self.top_long:
            heapq.heappop(self.longest)
        heapq.heappush(self.shortest, (-key, run, audio))
        if len(self.shortest) > self.top_short:
            heapq.heappop(self.shortest)


def main():
    ap = argparse.ArgumentParser("Hallucination sweep for a finetuned VoxCPM checkpoint")
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--output_dir", default="/workspace/indic_halluc_out")
    ap.add_argument("--languages", nargs="+", default=["all"],
                    help="Languages to sweep, or 'all' (default). "
                         f"Available: {', '.join(sorted(SENTENCES))}")
    ap.add_argument("--runs", type=int, default=200, help="Generations per sentence (default: 200)")
    ap.add_argument("--max_sentences", type=int, default=4, help="Sentences per language (default: 4)")
    ap.add_argument("--sentence_pick", choices=["shortest", "first"], default="shortest",
                    help="Which sentences to use. Short lines are where runaways showed up on "
                         "the Spanish speaker, so shortest is the default.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel generation processes, each with its own model copy and one "
                         "generation at a time (default: 1). ~8.6 GB of weights each.")
    ap.add_argument("--top_long", type=int, default=50, help="Longest clips saved per sentence (default: 50)")
    ap.add_argument("--top_short", type=int, default=15, help="Shortest clips saved per sentence (default: 15)")
    ap.add_argument("--retry_badcase", choices=["on", "off"], default="off",
                    help="VoxCPM's built-in cap+retry. off = raw model rate (default)")
    ap.add_argument("--trim", choices=["on", "off"], default="off",
                    help="Apply scripts/trim_silence.py (as gradio does) before measuring "
                         "and saving. off = raw durations (default). Either way the report "
                         "shows both, so one run tells you what trimming would change.")
    ap.add_argument("--trim_max_gap", type=float, default=2.0, help="trim: gap that ends the utterance")
    ap.add_argument("--trim_pad", type=float, default=0.25, help="trim: silence kept either side")
    ap.add_argument("--cfg_value", type=float, default=2.0)
    ap.add_argument("--inference_timesteps", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=600)
    ap.add_argument("--normalize", action="store_true")
    args = ap.parse_args()

    langs = sorted(SENTENCES) if "all" in args.languages else args.languages
    unknown = [l for l in langs if l not in SENTENCES]
    if unknown:
        raise SystemExit(f"Unknown language(s): {unknown}. Available: {', '.join(sorted(SENTENCES))}")

    retry = args.retry_badcase == "on"
    trim_on = args.trim == "on"
    out_root = Path(args.output_dir) / f"{'retry' if retry else 'raw'}_{'trimmed' if trim_on else 'untrimmed'}"
    out_root.mkdir(parents=True, exist_ok=True)

    # Build every job up front: one job == one generation.
    plan, jobs_list = [], []
    for lang in langs:
        prompt_audio, prompt_text = voice_for(lang)
        chosen = (
            sorted(SENTENCES[lang], key=len)[: args.max_sentences]
            if args.sentence_pick == "shortest"
            else SENTENCES[lang][: args.max_sentences]
        )
        for s_idx, text in enumerate(chosen, start=1):
            tag = f"{lang}_s{s_idx:02d}"
            plan.append((tag, lang, text))
            for run in range(1, args.runs + 1):
                jobs_list.append((tag, text, str(prompt_audio), prompt_text, run))

    total_gens = len(jobs_list)
    print(f"[Sweep] ckpt={args.ckpt_dir}", file=sys.stderr)
    print(f"[Sweep] built-in retry_badcase={'ON (ratio 6.0, up to 3 retries)' if retry else 'OFF — raw model'}",
          file=sys.stderr)
    print(f"[Sweep] trim_silence={'APPLIED' if trim_on else 'measured only'} "
          f"(max_gap={args.trim_max_gap}s pad={args.trim_pad}s) — both durations reported either way",
          file=sys.stderr)
    print(f"[Sweep] {args.runs} runs x {len(plan)} sentences ({len(langs)} languages) "
          f"= {total_gens:,} generations | {args.workers} worker(s) -> {out_root}", file=sys.stderr)

    cfg = {
        "ckpt_dir": args.ckpt_dir, "cfg_value": args.cfg_value,
        "inference_timesteps": args.inference_timesteps, "max_len": args.max_len,
        "normalize": args.normalize, "retry_badcase": retry, "trim_on": trim_on,
        "trim_max_gap": args.trim_max_gap, "trim_pad": args.trim_pad,
    }

    ctx = mp.get_context("spawn")            # CUDA cannot be forked
    jobs, results = ctx.Queue(), ctx.Queue()
    for j in jobs_list:
        jobs.put(j)
    for _ in range(args.workers):
        jobs.put(None)                       # one poison pill per worker

    procs = [ctx.Process(target=_worker, args=(r, cfg, jobs, results), daemon=True)
             for r in range(args.workers)]
    for p in procs:
        p.start()

    sr, ready, early = None, 0, []
    print(f"[Sweep] loading {args.workers} model copy(ies)...", file=sys.stderr)
    while ready < args.workers:
        msg = results.get()
        if msg[0] == "FATAL":
            for p in procs:
                p.terminate()
            raise SystemExit(f"worker {msg[1]} failed to load the model: {msg[2]}")
        if msg[0] == "READY":
            sr, ready = msg[2], ready + 1
            print(f"[Sweep]   worker {msg[1]} ready (sample_rate={sr})", file=sys.stderr)
        else:
            # A fast worker starts producing while a slower one is still
            # loading. Dropping those results here would leave the main loop
            # waiting forever for generations that already happened.
            early.append(msg)

    collectors = {tag: Collector(args.top_long, args.top_short) for tag, _, _ in plan}
    text_of = {tag: text for tag, _, text in plan}
    lang_of = {tag: lang for tag, lang, _ in plan}
    expected = {tag: args.runs for tag, _, _ in plan}
    records, all_clips, failures = [], [], 0
    sweep_t0 = time.perf_counter()
    bar = tqdm(total=total_gens, desc="sweep", unit="gen", file=sys.stderr, smoothing=0.02)

    done = 0
    while done < total_gens:
        msg = early.pop() if early else results.get()
        done += 1
        bar.update(1)
        if msg[0] == "ERROR":
            failures += 1
            bar.write(f"  {msg[1]} run {msg[2]} failed: {msg[3]}")
            expected[msg[1]] -= 1
        else:
            _, tag, run, raw, trim, vf, gap, trail, audio = msg
            c = collectors[tag]
            c.add(run, raw, trim, vf, gap, trail, audio, trim if trim_on else raw)
            bar.set_postfix(sent=f"{len(records)}/{len(plan)}", fails=failures, refresh=False)

        # A sentence is finished the moment its last clip lands.
        for tag, c in list(collectors.items()):
            if c.rows and len(c.rows) >= expected[tag]:
                finish(tag, lang_of[tag], text_of[tag], c, sr, out_root, args,
                       trim_on, records, all_clips)
                del collectors[tag]
                (out_root / "summary.json").write_text(
                    json.dumps(records, ensure_ascii=False, indent=2))

    bar.close()
    for p in procs:
        p.join(timeout=30)
    report(records, all_clips, out_root, args, trim_on, retry, time.perf_counter() - sweep_t0)


def finish(tag, lang, text, c, sr, out_root, args, trim_on, records, all_clips):
    """Stats + saved clips for one completed sentence."""
    outdir = out_root / tag
    outdir.mkdir(parents=True, exist_ok=True)
    rows = c.rows
    raw_durs = [r["raw"] for r in rows]
    trim_durs = [r["trim"] for r in rows]
    durs = trim_durs if trim_on else raw_durs
    median = float(np.median(durs))

    # Fit the rate from this run: a new checkpoint in a new language has no
    # measured ms/char to borrow.
    ms_per_char = 1000 * median / len(text)
    budget = SLOPE * median + CONST_SEC
    floor = max(0.3, MIN_RATIO * median)

    for key, run, audio in c.longest:
        sf.write(str(outdir / f"{tag}_long_{run:04d}_{key:.2f}s.wav"), audio, sr)
    for negkey, run, audio in c.shortest:
        sf.write(str(outdir / f"{tag}_short_{run:04d}_{-negkey:.2f}s.wav"), audio, sr)

    def kind_of(r):
        return "silent" if (r["gap"] > args.trim_max_gap or r["trail"] > args.trim_max_gap) else "babble"

    pick = (lambda r: r["trim"]) if trim_on else (lambda r: r["raw"])
    over = [r for r in rows if pick(r) > budget]
    under = [r for r in rows if pick(r) < floor]
    silent = [r for r in over if kind_of(r) == "silent"]
    babble = [r for r in over if kind_of(r) == "babble"]
    rescued = [r for r in rows if r["raw"] > budget and r["trim"] <= budget]
    removed = [r["raw"] - r["trim"] for r in rows]
    # Only an over-budget clip has a failure mode; labelling a healthy 1.8s clip
    # "babble" because it has no long gap would be nonsense.
    over_runs = {r["run"] for r in over}
    for r in rows:
        kind = kind_of(r) if r["run"] in over_runs else "ok"
        all_clips.append((r["raw"], r["trim"], kind, tag, r["run"]))

    print(f"\n### {tag}: {text!r} ({len(text)} chars)")
    print(f"  envelope   : fitted {ms_per_char:.1f} ms/char | floor {floor:.2f}s | budget {budget:.2f}s")
    print(f"  raw        : n={len(rows)} min={min(raw_durs):.2f}s "
          f"median={float(np.median(raw_durs)):.2f}s max={max(raw_durs):.2f}s")
    print(f"  trimmed    : min={min(trim_durs):.2f}s median={float(np.median(trim_durs)):.2f}s "
          f"max={max(trim_durs):.2f}s | removed {sum(removed):.1f}s total "
          f"(changed {sum(1 for x in removed if x > 0.05)} clips, max {max(removed):.2f}s)")
    print(f"  outliers   : over budget {len(over)} ({100*len(over)/len(rows):.2f}%) "
          f"[silent {len(silent)} / babble {len(babble)}] | "
          f"under floor {len(under)} ({100*len(under)/len(rows):.2f}%)")
    print(f"  trim verdict: rescued {len(rescued)} of {sum(1 for r in rows if r['raw'] > budget)} "
          f"over-budget clips")
    if over:
        print("  worst clips (raw -> trimmed):")
        for r in sorted(over, key=lambda r: -r["raw"])[:20]:
            print(f"    {r['raw']:6.2f}s -> {r['trim']:6.2f}s  voiced={r['voiced']:4.2f} "
                  f"gap={r['gap']:5.2f}s tail={r['trail']:5.2f}s  {kind_of(r).upper():6s} (run {r['run']})")
    histogram(durs)

    records.append({
        "tag": tag, "language": lang, "chars": len(text), "text": text,
        "n": len(rows), "ms_per_char": ms_per_char, "floor": floor, "budget": budget,
        "raw_min": min(raw_durs), "raw_median": float(np.median(raw_durs)), "raw_max": max(raw_durs),
        "trim_median": float(np.median(trim_durs)), "trim_max": max(trim_durs),
        "over": len(over), "under": len(under),
        "silent": len(silent), "babble": len(babble),
        "rescued": len(rescued), "removed_s": sum(removed),
    })


def report(records, all_clips, out_root, args, trim_on, retry, wall):
    if not records:
        print("\nNo results.")
        return
    n = sum(r["n"] for r in records)
    over = sum(r["over"] for r in records)
    under = sum(r["under"] for r in records)
    silent = sum(r["silent"] for r in records)
    babble = sum(r["babble"] for r in records)
    rescued = sum(r["rescued"] for r in records)
    removed = sum(r["removed_s"] for r in records)

    W = 104
    print("\n" + "=" * W)
    print(f"SWEEP COMPLETE — {n:,} generations in {wall/3600:.2f}h "
          f"({wall/max(1,n):.2f}s each) | retry_badcase={'on' if retry else 'off'} | "
          f"trim={'applied' if trim_on else 'measured'}")
    print("=" * W)

    print("\nPER SENTENCE")
    print(f"{'tag':<16}{'chars':>6}{'n':>6}{'med':>7}{'max':>8}{'trim med':>9}{'trim max':>9}"
          f"{'over':>6}{'silent':>7}{'babble':>7}{'under':>6}{'saved s':>9}")
    print("-" * W)
    for r in sorted(records, key=lambda r: -r["over"]):
        print(f"{r['tag']:<16}{r['chars']:>6}{r['n']:>6}{r['raw_median']:>7.2f}{r['raw_max']:>8.2f}"
              f"{r['trim_median']:>9.2f}{r['trim_max']:>9.2f}{r['over']:>6}{r['silent']:>7}"
              f"{r['babble']:>7}{r['under']:>6}{r['removed_s']:>9.1f}")

    print("\nPER LANGUAGE")
    print(f"{'language':<14}{'n':>7}{'over':>7}{'rate':>8}{'silent':>8}{'babble':>8}{'under':>7}{'saved s':>9}")
    print("-" * W)
    for lang in sorted({r["language"] for r in records}):
        rs = [r for r in records if r["language"] == lang]
        ln = sum(r["n"] for r in rs); lo = sum(r["over"] for r in rs)
        print(f"{lang:<14}{ln:>7}{lo:>7}{100*lo/max(1,ln):>7.2f}%{sum(r['silent'] for r in rs):>8}"
              f"{sum(r['babble'] for r in rs):>8}{sum(r['under'] for r in rs):>7}"
              f"{sum(r['removed_s'] for r in rs):>9.1f}")

    print("\nWORST 20 CLIPS OVERALL (raw -> trimmed)")
    print("-" * W)
    for raw, trim, kind, tag, run in sorted(all_clips, key=lambda c: -c[0])[:20]:
        print(f"  {raw:7.2f}s -> {trim:7.2f}s  {kind.upper():6s}  {tag} run {run:04d}")

    print("\nVERDICT")
    print("-" * W)
    print(f"  over budget      : {over} / {n}  ({100*over/max(1,n):.2f}%)")
    print(f"  under floor      : {under} / {n}  ({100*under/max(1,n):.2f}%)")
    if over:
        print(f"  failure mode     : {silent} silent ({100*silent/over:.0f}%) / "
              f"{babble} babble ({100*babble/over:.0f}%)")
        print(f"  trimming rescued : {rescued} of {over} over-budget clips "
              f"({100*rescued/over:.0f}%) — the rest are still over budget after trimming")
        if babble > silent:
            print("  => BABBLE dominates: trimming cannot fix this. The generation has to be")
            print("     detected and redone (duration cap + retry), as on the Spanish speaker.")
        else:
            print("  => SILENT runaways dominate: trimming is the right lever here, and the")
            print("     numbers above are what it buys you.")
    else:
        print("  no clip exceeded its budget — this checkpoint did not reproduce the problem")
        print(f"  at {args.runs} runs/sentence. Raise --runs before concluding it is absent.")
    print(f"  silence removed  : {removed:.1f}s across the sweep")

    with (out_root / "durations.csv").open("w") as f:
        f.write("tag,run,raw_seconds,trimmed_seconds,kind\n")
        for raw, trim, kind, tag, run in all_clips:
            f.write(f"{tag},{run},{raw:.3f},{trim:.3f},{kind}\n")
    print(f"\n  wrote {out_root/'summary.json'} and {out_root/'durations.csv'} "
          f"({len(all_clips):,} rows) — re-analyse without regenerating.")
    print(f"  clips: {out_root}/<tag>/")


if __name__ == "__main__":
    main()
