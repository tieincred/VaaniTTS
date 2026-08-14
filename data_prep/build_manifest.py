#!/usr/bin/env python3
"""Build a VoxCPM training manifest (JSONL) from a directory of audio + transcripts.

One JSON object per line, which is exactly what `voxcpm.training.data.load_audio_text_datasets`
expects:

    {"audio": "/abs/path/clip.wav", "text": "...", "duration": 4.373, "dataset_id": 0,
     "language": "Marathi", "speaker": "Marathi", "ref_audio": "...", "ref_duration": 6.1}

`audio` and `text` are required by the trainer; everything else is optional but pays for
itself:

  * `duration`      — lets the trainer's max_batch_tokens filter estimate sequence lengths
                      from the manifest instead of decoding every clip (hours -> seconds on
                      a multi-million-clip corpus).
  * `ref_duration`  — same, for the voice-cloning reference clip.
  * `dataset_id`    — per-corpus embedding index. Must be contiguous from 0 across the whole
                      merged manifest; use merge_manifests.py to renumber.
  * `language` /
    `speaker`       — ignored by the trainer, used by split_manifest.py (stratification) and
                      validate_manifest.py (per-script text checks).

Two input layouts are supported.

Layout A — transcripts.txt per directory (the Indic corpus layout):

    <root>/Marathi/01.wav, 02.wav, ..., transcripts.txt   # "01.wav<TAB>नमस्कार, तुम्ही कसे आहात?"
    <root>/Tamil/...

    python data_prep/build_manifest.py \
        --root /workspace/ft_samples1160kVC_marathi_trimmed \
        --out manifests/marathi.jsonl --dataset-id 0

Layout B — one text per line, wavs numbered in text order (single-speaker TTS dumps):

    python data_prep/build_manifest.py \
        --text-file kavya_texts_unique.txt --wav-dir wavs \
        --wav-pattern 'kavya_{i:04d}.wav' --lang Hindi \
        --out manifests/kavya.jsonl

Voice cloning: pass --ref-frac to attach a `ref_audio` to a fraction of the clips. The
reference is drawn from the same group (--ref-group, default the clip's own directory, i.e.
the same speaker/language in Layout A) so a Tamil clip never gets a Marathi reference.
"""
import argparse
import json
import random
import re
import sys
import unicodedata
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import soundfile as sf  # header-only reads, handles wav/flac/ogg/mp3
except ImportError:
    sf = None

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a")


def audio_seconds(path: str) -> float:
    """Duration from the file header only -- never decodes the samples."""
    if sf is not None:
        try:
            info = sf.info(path)
            return info.frames / info.samplerate if info.samplerate else 0.0
        except Exception:
            pass
    try:
        with wave.open(path, "rb") as w:
            rate = w.getframerate()
            return w.getnframes() / rate if rate else 0.0
    except Exception:
        return 0.0


def normalize_text(text: str, form: str, collapse_ws: bool) -> str:
    """
    NFC by default: Indic scripts have both composed and decomposed encodings of the same
    grapheme (e.g. Devanagari क + ि vs the precomposed form, Kannada/Telugu vowel signs,
    Urdu Arabic-script presentation forms). Two spellings of one word tokenize differently,
    so a mixed-normalization corpus silently splits the model's learning signal. Normalize
    once here, and use the same form at inference.
    """
    if form and form.lower() != "none":
        text = unicodedata.normalize(form.upper(), text)
    if collapse_ws:
        text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_transcripts(path: Path, delimiter: str) -> "list[tuple[str, str]]":
    """
    Parse a transcripts file into [(audio_filename, text)].

    Accepts TAB- or '|'-separated `filename<sep>text`, auto-detecting per line when
    --delimiter auto (the default) so a corpus that mixes both still loads.
    """
    pairs = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        if delimiter == "auto":
            sep = "\t" if "\t" in line else ("|" if "|" in line else None)
        else:
            sep = delimiter
        if sep is None:
            print(f"  ! {path}:{lineno}: no delimiter found, skipping", file=sys.stderr)
            continue
        name, _, text = line.partition(sep)
        name, text = name.strip(), text.strip()
        if not name or not text:
            print(f"  ! {path}:{lineno}: empty filename or text, skipping", file=sys.stderr)
            continue
        pairs.append((name, text))
    return pairs


def collect_layout_a(root: Path, transcripts_name: str, delimiter: str):
    """Walk `root` for transcript files; yields (wav_path, text, group_dir)."""
    transcript_files = sorted(root.rglob(transcripts_name))
    if not transcript_files:
        sys.exit(
            f"no '{transcripts_name}' found under {root}.\n"
            f"Expected <root>/<Language>/{transcripts_name} (see --transcripts-name), or use "
            f"--text-file/--wav-dir for the numbered-filename layout."
        )
    items, n_missing = [], 0
    for tf in transcript_files:
        for name, text in parse_transcripts(tf, delimiter):
            wav = tf.parent / name
            if not wav.exists():
                # transcripts.txt commonly lists clips that failed generation/denoising
                stem_hits = [p for p in tf.parent.glob(Path(name).stem + ".*") if p.suffix in AUDIO_EXTS]
                if not stem_hits:
                    n_missing += 1
                    continue
                wav = stem_hits[0]
            items.append((wav, text, tf.parent))
    print(f"transcript files: {len(transcript_files)} | clips listed: {len(items) + n_missing} | missing audio: {n_missing}")
    return items, n_missing


def collect_layout_b(text_file: Path, wav_dir: Path, pattern: str):
    """Pair line i of `text_file` with wav_dir/<pattern formatted with i>; 1-indexed."""
    if not text_file.exists():
        sys.exit(f"no text file: {text_file}")
    if not wav_dir.is_dir():
        sys.exit(f"no wav dir: {wav_dir}")
    lines = [l.rstrip("\n") for l in text_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    items, n_missing = [], 0
    for i, text in enumerate(lines, start=1):
        try:
            name = pattern.format(i=i)
        except (KeyError, IndexError) as e:
            sys.exit(f"bad --wav-pattern {pattern!r}: {e}. Use a '{{i}}' field, e.g. 'kavya_{{i:04d}}.wav'")
        wav = wav_dir / name
        if wav.exists():
            items.append((wav, text, wav_dir))
        else:
            n_missing += 1
    print(f"text lines: {len(lines)} | missing audio: {n_missing}")
    return items, n_missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    src = ap.add_argument_group("input (Layout A: --root, or Layout B: --text-file + --wav-dir)")
    src.add_argument("--root", help="Layout A: directory tree containing per-directory transcript files")
    src.add_argument("--transcripts-name", default="transcripts.txt", help="transcript filename to look for (default: transcripts.txt)")
    src.add_argument("--delimiter", default="auto", choices=["auto", "tab", "pipe"],
                     help="transcript field separator (default: auto-detect TAB or |)")
    src.add_argument("--text-file", help="Layout B: one target text per line")
    src.add_argument("--wav-dir", help="Layout B: directory holding the numbered wavs")
    src.add_argument("--wav-pattern", default="{i:04d}.wav",
                     help="Layout B: filename template, '{i}' is the 1-based line number (default: {i:04d}.wav)")

    meta = ap.add_argument_group("metadata")
    meta.add_argument("--dataset-id", type=int, default=0,
                      help="dataset_id for every entry (default: 0). Ids must be contiguous from 0 across "
                           "the final merged manifest -- merge_manifests.py renumbers for you.")
    meta.add_argument("--lang", default=None,
                      help="language label for every entry (default: the clip's parent directory name)")
    meta.add_argument("--speaker", default=None,
                      help="speaker label for every entry (default: the clip's parent directory name)")

    filt = ap.add_argument_group("filtering")
    filt.add_argument("--min-dur", type=float, default=1.0, help="drop clips shorter than this (seconds)")
    filt.add_argument("--max-dur", type=float, default=30.0,
                      help="drop clips longer than this (seconds). Long clips dominate GPU memory: attention "
                           "in the diffusion estimator is quadratic in frames, so a few 60s clips can OOM a "
                           "run that is otherwise comfortable.")
    filt.add_argument("--min-chars", type=int, default=1, help="drop entries with fewer text characters")
    filt.add_argument("--max-chars", type=int, default=0, help="drop entries with more text characters (0 = no limit)")
    filt.add_argument("--drop-duplicate-text", action="store_true",
                      help="keep only the first clip for each distinct text within a group")

    textg = ap.add_argument_group("text")
    textg.add_argument("--unicode-norm", default="NFC", choices=["NFC", "NFKC", "NFD", "none"],
                       help="Unicode normalization form applied to every text (default: NFC)")
    textg.add_argument("--no-collapse-ws", action="store_true", help="keep original whitespace runs")

    refg = ap.add_argument_group("voice-cloning reference audio")
    refg.add_argument("--ref-frac", type=float, default=0.0,
                      help="fraction of clips given a ref_audio (default: 0 = none). ~0.3-0.4 is a reasonable "
                           "mix when you want the checkpoint to keep its cloning ability.")
    refg.add_argument("--ref-group", default="dir", choices=["dir", "language", "speaker", "all"],
                      help="pool references are drawn from (default: dir = same directory, i.e. same "
                           "speaker/language in Layout A). 'all' allows cross-speaker references.")
    refg.add_argument("--ref-min-dur", type=float, default=3.0, help="minimum duration of a clip used as a reference")
    refg.add_argument("--ref-max-dur", type=float, default=15.0, help="maximum duration of a clip used as a reference")

    out = ap.add_argument_group("output")
    out.add_argument("--out", default=None, help="output JSONL path (default: manifest.jsonl next to this script)")
    out.add_argument("--audio-prefix", default=None,
                     help="root prepended to a relative audio path, e.g. the data root on the training machine")
    out.add_argument("--relative-to", default=None,
                     help="write audio paths relative to this directory instead of absolute")
    out.add_argument("--workers", type=int, default=16, help="threads for header duration reads")
    out.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if bool(args.root) == bool(args.text_file):
        ap.error("pass exactly one of --root (Layout A) or --text-file (Layout B)")
    if args.text_file and not args.wav_dir:
        ap.error("--text-file requires --wav-dir")

    random.seed(args.seed)
    script_dir = Path(__file__).resolve().parent
    out_path = Path(args.out) if args.out else script_dir / "manifest.jsonl"
    delimiter = {"auto": "auto", "tab": "\t", "pipe": "|"}[args.delimiter]

    # --- pass 1: pair audio with text -------------------------------------- #
    if args.root:
        items, _ = collect_layout_a(Path(args.root).resolve(), args.transcripts_name, delimiter)
    else:
        items, _ = collect_layout_b(Path(args.text_file).resolve(), Path(args.wav_dir).resolve(), args.wav_pattern)
    if not items:
        sys.exit("no (audio, text) pairs found -- nothing to write")

    # --- pass 2: durations from headers, in parallel ------------------------ #
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        durs = list(tqdm(pool.map(lambda it: audio_seconds(str(it[0])), items),
                         total=len(items), desc="durations", unit="clip"))

    # --- pass 3: filter + build entries ------------------------------------ #
    def audio_path(wav: Path) -> str:
        if args.relative_to:
            try:
                rel = str(wav.relative_to(Path(args.relative_to).resolve()))
            except ValueError:
                rel = str(wav)
        else:
            rel = str(wav)
        return f"{args.audio_prefix.rstrip('/')}/{rel}" if args.audio_prefix else rel

    collapse_ws = not args.no_collapse_ws
    entries = []
    seen_text = defaultdict(set)
    n_dur, n_chars, n_dup, n_unreadable = 0, 0, 0, 0

    for (wav, raw_text, group_dir), dur in zip(items, durs):
        if dur <= 0:
            n_unreadable += 1
            continue
        if not (args.min_dur <= dur <= args.max_dur):
            n_dur += 1
            continue
        text = normalize_text(raw_text, args.unicode_norm, collapse_ws)
        if len(text) < args.min_chars or (args.max_chars and len(text) > args.max_chars):
            n_chars += 1
            continue
        group = group_dir.name
        if args.drop_duplicate_text:
            if text in seen_text[group]:
                n_dup += 1
                continue
            seen_text[group].add(text)
        entries.append({
            "audio": audio_path(wav),
            "text": text,
            "duration": round(dur, 3),
            "dataset_id": args.dataset_id,
            "language": args.lang or group,
            "speaker": args.speaker or group,
            "_group": {"dir": str(group_dir), "language": args.lang or group,
                       "speaker": args.speaker or group, "all": "all"}[args.ref_group],
        })

    if not entries:
        sys.exit(f"every clip was filtered out (duration {args.min_dur}-{args.max_dur}s, "
                 f"chars >= {args.min_chars}) -- check the input paths and thresholds")

    # --- pass 4: assign ref_audio within each group ------------------------- #
    n_ref = 0
    if args.ref_frac > 0:
        pool_by_group = defaultdict(list)
        for e in entries:
            if args.ref_min_dur <= e["duration"] <= args.ref_max_dur:
                pool_by_group[e["_group"]].append((e["audio"], e["duration"]))
        thin = [g for g, p in pool_by_group.items() if len(p) < 2]
        if thin:
            print(f"note: {len(thin)} group(s) have <2 clips in the {args.ref_min_dur}-{args.ref_max_dur}s "
                  f"reference window and will get no ref_audio: {', '.join(sorted(thin)[:5])}"
                  f"{' ...' if len(thin) > 5 else ''}")
        for e in entries:
            pool = pool_by_group.get(e["_group"], ())
            if len(pool) < 2 or random.random() >= args.ref_frac:
                continue
            for _ in range(5):  # a handful of draws is enough to avoid self-reference
                cand, cand_dur = random.choice(pool)
                if cand != e["audio"]:
                    e["ref_audio"] = cand
                    e["ref_duration"] = cand_dur
                    n_ref += 1
                    break

    # --- write ------------------------------------------------------------- #
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for e in entries:
            e.pop("_group", None)
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    total_hours = sum(e["duration"] for e in entries) / 3600
    print(f"\nkept: {len(entries)} clips | {total_hours:.2f} h | dataset_id={args.dataset_id}")
    print(f"dropped -> unreadable: {n_unreadable} | duration: {n_dur} | text length: {n_chars} | duplicate text: {n_dup}")
    if args.ref_frac > 0:
        print(f"ref_audio assigned: {n_ref} ({100 * n_ref / len(entries):.0f}%, target {100 * args.ref_frac:.0f}%)")

    by_lang = defaultdict(lambda: [0, 0.0])
    for e in entries:
        by_lang[e["language"]][0] += 1
        by_lang[e["language"]][1] += e["duration"]
    print(f"\n{'language':<20}{'clips':>10}{'hours':>10}")
    for lang in sorted(by_lang):
        n, secs = by_lang[lang]
        print(f"{lang:<20}{n:>10}{secs / 3600:>10.2f}")
    print(f"\n-> {out_path}")


if __name__ == "__main__":
    main()
