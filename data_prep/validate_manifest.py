#!/usr/bin/env python3
"""Audit a VoxCPM manifest before spending GPU hours on it.

Every check here corresponds to a failure that otherwise shows up mid-training, often
hours in: a missing wav crashes the dataloader, a wrong sample rate silently pitch-shifts
the corpus, a non-contiguous dataset_id mis-indexes the dataset embedding, a
wrong-script transcript teaches the model to read Tamil text as Hindi speech.

    python data_prep/validate_manifest.py --manifest manifests/merged.jsonl \
        --expect-sample-rate 16000

    # drop the bad entries into a clean manifest instead of just reporting them
    python data_prep/validate_manifest.py --manifest manifests/merged.jsonl \
        --expect-sample-rate 16000 --write-clean

Categories prefixed WARN do not reject an entry; everything else does.

Checks:
  audio        path exists, header is readable, duration within --min-dur/--max-dur and
               consistent with the manifest `duration`
  sample rate  reported per rate, compared against --expect-sample-rate. Mismatches are a
               WARN, not an error: the dataloader casts the column to
               datasets.Audio(sampling_rate=...), which resamples on decode (and downmixes
               stereo to mono). Rates *below* the target are the ones worth acting on --
               upsampling adds no bandwidth back.
  text         non-empty, no control characters, NFC-normalized, and predominantly in the
               script expected for `language` (code-switched Latin/digits are allowed)
  ref_audio    exists and is readable when present
  dataset_id   integer, contiguous from 0 (see merge_manifests.py)
  duplicates   the same `audio` appearing more than once

It also prints a duration/estimated-frame distribution, which is what you use to choose
max_batch_tokens: the trainer keeps a sample only if
`text_tokens + ceil(duration * vae_fps / patch_size) + overhead <= max_batch_tokens // batch_size`.
"""
import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

# Unicode blocks per language label, so a transcript in the wrong script is caught.
SCRIPT_RANGES = {
    "hindi": [(0x0900, 0x097F)],
    "marathi": [(0x0900, 0x097F)],
    "nepali": [(0x0900, 0x097F)],
    "sanskrit": [(0x0900, 0x097F)],
    "bengali": [(0x0980, 0x09FF)],
    "assamese": [(0x0980, 0x09FF)],
    "punjabi": [(0x0A00, 0x0A7F)],
    "gujarati": [(0x0A80, 0x0AFF)],
    "gujrati": [(0x0A80, 0x0AFF)],   # spelling used by some corpora
    "odia": [(0x0B00, 0x0B7F)],
    "oriya": [(0x0B00, 0x0B7F)],
    "tamil": [(0x0B80, 0x0BFF)],
    "telugu": [(0x0C00, 0x0C7F)],
    "kannada": [(0x0C80, 0x0CFF)],
    "malayalam": [(0x0D00, 0x0D7F)],
    "sinhala": [(0x0D80, 0x0DFF)],
    "urdu": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "english": [(0x0041, 0x005A), (0x0061, 0x007A)],
}


def script_fraction(text: str, language: str):
    """
    Fraction of *letters* that fall in the expected script. Returns None when the language
    is unknown or the text has no letters. Latin letters are excluded from the denominator
    for non-Latin languages: Indic corpora code-switch English words constantly ("Hello,
    मैं आपकी सहायता के लिए यहाँ हूँ"), and penalising that would flag half a real corpus.
    """
    ranges = SCRIPT_RANGES.get((language or "").strip().lower())
    if not ranges:
        return None
    is_english = (language or "").strip().lower() == "english"
    hits = total = 0
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        in_script = any(lo <= cp <= hi for lo, hi in ranges)
        if not in_script and not is_english and cp < 0x0250:
            continue  # code-switched Latin: neither a hit nor a miss
        total += 1
        hits += in_script
    return hits / total if total else None


def probe(path: str):
    """Header-only probe -> (ok, sample_rate, channels, duration, error)."""
    p = Path(path)
    if not p.exists():
        return False, 0, 0, 0.0, "missing file"
    if sf is None:
        return True, 0, 0, 0.0, ""  # cannot probe without soundfile; existence is all we check
    try:
        info = sf.info(path)
        dur = info.frames / info.samplerate if info.samplerate else 0.0
        return True, info.samplerate, info.channels, dur, ""
    except Exception as e:
        return False, 0, 0, 0.0, f"unreadable: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="JSONL manifest to audit")
    ap.add_argument("--expect-sample-rate", type=int, default=0,
                    help="the AudioVAE encoder rate from your training config, e.g. 16000 (0 = just report what "
                         "is found). Mismatches are warnings -- the dataloader resamples -- but clips *below* "
                         "this rate were upsampled and carry no detail above their own Nyquist.")
    ap.add_argument("--min-dur", type=float, default=0.5, help="flag clips shorter than this")
    ap.add_argument("--max-dur", type=float, default=30.0, help="flag clips longer than this")
    ap.add_argument("--dur-tolerance", type=float, default=0.25,
                    help="flag when the manifest `duration` differs from the file by more than this many seconds")
    ap.add_argument("--min-script-frac", type=float, default=0.5,
                    help="flag a transcript whose expected-script letter fraction is below this (0 = skip check)")
    ap.add_argument("--check-audio", dest="check_audio", action="store_true", default=True,
                    help="probe every audio file (default)")
    ap.add_argument("--no-check-audio", dest="check_audio", action="store_false",
                    help="skip audio probing (text/id checks only -- fast on multi-million-clip manifests)")
    ap.add_argument("--check-ref-audio", action="store_true", help="also probe every ref_audio")
    ap.add_argument("--vae-fps", type=float, default=25.0,
                    help="AudioVAE frames per second, for the length histogram (sample_rate / hop_length)")
    ap.add_argument("--patch-size", type=int, default=2, help="model patch_size, for the length histogram")
    ap.add_argument("--write-clean", action="store_true",
                    help="write <manifest>.clean.jsonl (passing entries) and <manifest>.rejected.jsonl")
    ap.add_argument("--max-report", type=int, default=15, help="example failures to print per category")
    ap.add_argument("--workers", type=int, default=32, help="threads for audio header probes")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    if not manifest.exists():
        sys.exit(f"no such manifest: {manifest}")
    if args.check_audio and sf is None:
        print("warning: soundfile not installed -- audio checks reduce to file existence.\n"
              "         install with: uv pip install soundfile", file=sys.stderr)

    rows, bad_json = [], 0
    with open(manifest, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((lineno, json.loads(line)))
            except json.JSONDecodeError:
                bad_json += 1
    print(f"loaded {len(rows)} entries from {manifest}" + (f" ({bad_json} unparseable lines)" if bad_json else ""))
    if not rows:
        sys.exit("manifest is empty")

    problems = defaultdict(list)   # category -> [(lineno, detail)]
    rejected = set()               # linenos that fail a hard check

    # ---- schema, text, ids, duplicates ------------------------------------- #
    seen_audio = {}
    ids = []
    for lineno, r in rows:
        for key in ("audio", "text"):
            if not r.get(key):
                problems[f"missing/empty '{key}'"].append((lineno, str(r.get("audio", ""))[:80]))
                rejected.add(lineno)

        audio = r.get("audio")
        if audio:
            if audio in seen_audio:
                problems["WARN duplicate audio path (expected if merge_manifests.py --weight was used)"].append(
                    (lineno, f"{audio} (first seen line {seen_audio[audio]})"))
            else:
                seen_audio[audio] = lineno

        text = r.get("text") or ""
        if text:
            if any(unicodedata.category(ch) == "Cc" and ch not in "\t" for ch in text):
                problems["control characters in text"].append((lineno, repr(text[:60])))
                rejected.add(lineno)
            if text != unicodedata.normalize("NFC", text):
                problems["text not NFC-normalized"].append((lineno, repr(text[:60])))
            if args.min_script_frac > 0:
                frac = script_fraction(text, r.get("language", ""))
                if frac is not None and frac < args.min_script_frac:
                    problems[f"script mismatch (<{args.min_script_frac:.0%} expected script)"].append(
                        (lineno, f"{r.get('language')}: {text[:50]!r} ({frac:.0%})"))

        did = r.get("dataset_id")
        if did is not None:
            if isinstance(did, bool) or not isinstance(did, int):
                problems["non-integer dataset_id"].append((lineno, repr(did)))
                rejected.add(lineno)
            else:
                ids.append(did)

    if ids:
        distinct = sorted(set(ids))
        expected = list(range(len(distinct)))
        if distinct != expected:
            gaps = [i for i in expected if i not in set(distinct)]
            print(f"\nERROR: dataset_id values are not contiguous from 0.\n"
                  f"  found : {distinct[:20]}{' ...' if len(distinct) > 20 else ''}\n"
                  f"  gaps  : {gaps[:20]}{' ...' if len(gaps) > 20 else ''}\n"
                  f"  The trainer sets dataset_cnt = max(dataset_id) + 1 and indexes a dataset embedding\n"
                  f"  of that size, so gaps waste rows and any id >= dataset_cnt would be out of range.\n"
                  f"  Fix: python data_prep/merge_manifests.py {manifest} --id-by source --out {manifest.stem}_renumbered.jsonl")
    elif rows:
        print("note: no dataset_id present -- the trainer will treat the whole manifest as dataset_id 0")

    # ---- audio probes ------------------------------------------------------- #
    durations = []
    if args.check_audio:
        paths = [r.get("audio") or "" for _, r in rows]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(tqdm(pool.map(probe, paths), total=len(paths), desc="probing audio", unit="clip"))

        rates, channels = Counter(), Counter()
        for (lineno, r), (ok, rate, ch, dur, err) in zip(rows, results):
            if not r.get("audio"):
                continue
            if not ok:
                problems[f"audio {err.split(':')[0]}"].append((lineno, f"{r['audio']} ({err})"))
                rejected.add(lineno)
                continue
            if rate:
                rates[rate] += 1
                channels[ch] += 1
                # Not fatal: load_audio_text_datasets casts the column to
                # datasets.Audio(sampling_rate=...), which resamples on decode and downmixes
                # to mono. Both are still worth knowing about -- see the summary below.
                if args.expect_sample_rate and rate < args.expect_sample_rate:
                    problems[f"WARN sample rate below {args.expect_sample_rate} (upsampled, no real bandwidth)"].append(
                        (lineno, f"{r['audio']} ({rate} Hz)"))
                if ch != 1:
                    problems["WARN not mono (downmixed on load)"].append((lineno, f"{r['audio']} ({ch} channels)"))
            if dur:
                durations.append(dur)
                if dur < args.min_dur or dur > args.max_dur:
                    problems[f"duration outside {args.min_dur}-{args.max_dur}s"].append((lineno, f"{r['audio']} ({dur:.2f}s)"))
                    rejected.add(lineno)
                claimed = r.get("duration")
                if claimed is not None and abs(float(claimed) - dur) > args.dur_tolerance:
                    problems["manifest duration disagrees with file"].append(
                        (lineno, f"{r['audio']} manifest={float(claimed):.2f}s file={dur:.2f}s"))

        if rates:
            print(f"\nsample rates: " + ", ".join(f"{r} Hz x{n}" for r, n in rates.most_common()))
            print(f"channels:     " + ", ".join(f"{c}ch x{n}" for c, n in channels.most_common()))
            if args.expect_sample_rate:
                n_above = sum(n for r, n in rates.items() if r > args.expect_sample_rate)
                n_below = sum(n for r, n in rates.items() if r < args.expect_sample_rate)
                if n_above:
                    print(f"  {n_above} clip(s) above {args.expect_sample_rate} Hz -- resampled down on every "
                          f"epoch by the dataloader. Correct, but it costs CPU: raise num_workers, or "
                          f"pre-resample the corpus once if the dataloader becomes the bottleneck.")
                if n_below:
                    print(f"  {n_below} clip(s) below {args.expect_sample_rate} Hz -- upsampled, so they carry no "
                          f"detail above their own Nyquist. Trainable, but they teach the model band-limited speech.")

    if args.check_ref_audio:
        ref_rows = [(lineno, r["ref_audio"]) for lineno, r in rows if r.get("ref_audio")]
        if ref_rows:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                ref_results = list(tqdm(pool.map(probe, [p for _, p in ref_rows]),
                                        total=len(ref_rows), desc="probing ref_audio", unit="clip"))
            for (lineno, path), (ok, _, _, dur, err) in zip(ref_rows, ref_results):
                if not ok:
                    problems["ref_audio unusable"].append((lineno, f"{path} ({err})"))
                    rejected.add(lineno)
        print(f"\nentries with ref_audio: {len(ref_rows)} ({100 * len(ref_rows) / len(rows):.0f}%)")

    # ---- length distribution ------------------------------------------------ #
    if durations:
        durations.sort()
        def pct(p):
            return durations[min(len(durations) - 1, int(p / 100 * len(durations)))]
        total_h = sum(durations) / 3600
        print(f"\ndurations: {len(durations)} clips | {total_h:.2f} h | "
              f"p50={pct(50):.1f}s p90={pct(90):.1f}s p99={pct(99):.1f}s max={durations[-1]:.1f}s")
        frames = lambda d: int(d * args.vae_fps / max(1, args.patch_size))
        print(f"estimated patched audio frames (vae_fps={args.vae_fps:g}, patch_size={args.patch_size}): "
              f"p50={frames(pct(50))} p90={frames(pct(90))} p99={frames(pct(99))} max={frames(durations[-1])}")
        print("  -> max_batch_tokens // batch_size must exceed these (plus text tokens and ~2-4 overhead), "
              "or the trainer silently drops the long tail")

    # ---- report ------------------------------------------------------------- #
    if problems:
        print("\n" + "=" * 72)
        print("PROBLEMS")
        print("=" * 72)
        # errors first (they reject entries), then WARN categories
        for category in sorted(problems, key=lambda c: (c.startswith("WARN"), -len(problems[c]))):
            items = problems[category]
            print(f"\n{category}: {len(items)}")
            for lineno, detail in items[: args.max_report]:
                print(f"  line {lineno}: {detail}")
            if len(items) > args.max_report:
                print(f"  ... and {len(items) - args.max_report} more")
    else:
        print("\nno problems found")

    n_ok = len(rows) - len(rejected)
    print(f"\nsummary: {n_ok}/{len(rows)} entries usable, {len(rejected)} rejected")

    if args.write_clean:
        clean_path = manifest.with_suffix(".clean.jsonl")
        rej_path = manifest.with_suffix(".rejected.jsonl")
        with open(clean_path, "w", encoding="utf-8") as cf, open(rej_path, "w", encoding="utf-8") as rf:
            for lineno, r in rows:
                target = rf if lineno in rejected else cf
                target.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"-> {clean_path} ({n_ok} entries)")
        print(f"-> {rej_path} ({len(rejected)} entries)")

    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
