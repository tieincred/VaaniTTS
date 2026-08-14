#!/usr/bin/env python3
"""
Post-process VoxCPM outputs: drop the trailing dead air left by EOS failures.

The generations that run to max_len are not the model rambling -- it says the
line, then emits near-silence (and occasional sub-audible blips) until the cap.
So a plain "trim the tail" is not enough: the blips look like speech to a naive
threshold and would be kept. This instead segments the file and cuts at the
first gap longer than --max_gap, on the assumption that a real sentence never
pauses that long mid-utterance. Everything after that gap is discarded.

Non-destructive by default: writes to --output_dir, mirroring the input tree
(transcripts.txt files are copied along). Pass --in_place to overwrite instead.

Preview first (writes nothing):

    python scripts/trim_silence.py --input_dir /workspace/ft_samples1160k --dry_run

Apply to a copy:

    python scripts/trim_silence.py --input_dir /workspace/ft_samples1160k \
        --output_dir /workspace/ft_samples1160k_trimmed

Apply in place (overwrites originals):

    python scripts/trim_silence.py --input_dir /workspace/ft_samples1160k --in_place
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def frame_db(x, sr, frame_ms=25.0, hop_ms=10.0):
    """Frame-wise RMS in dB, plus the hop size in seconds."""
    fl, hp = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(x) < fl:
        return np.array([]), hp / sr
    n = 1 + (len(x) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    rms = np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12), hp / sr


def speech_segments(x, sr, drop_db, min_seg):
    """[(start_s, end_s)] of speech, using a threshold relative to the loud parts."""
    db, hop = frame_db(x, sr)
    if db.size == 0:
        return []
    thr = np.percentile(db, 95) - drop_db
    voiced = db > thr

    segs, start = [], None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start * hop, i * hop))
            start = None
    if start is not None:
        segs.append((start * hop, len(voiced) * hop))
    return [s for s in segs if s[1] - s[0] >= min_seg]


def trim_bounds(x, sr, args):
    """Return (start_s, end_s) to keep, or None if the file has no usable speech."""
    segs = speech_segments(x, sr, args.drop_db, args.min_seg)
    if not segs:
        return None

    # Walk forward from the first segment; the first gap longer than max_gap
    # ends the utterance -- everything after it is EOS-failure garbage.
    end = segs[0][1]
    for prev, cur in zip(segs, segs[1:]):
        if cur[0] - prev[1] > args.max_gap:
            break
        end = cur[1]

    start = segs[0][0]
    return max(0.0, start - args.pad), min(len(x) / sr, end + args.pad)


def main():
    ap = argparse.ArgumentParser("Trim EOS-failure dead air from VoxCPM output folders")
    ap.add_argument("--input_dir", required=True, help="Folder of generated wavs (searched recursively)")
    ap.add_argument("--output_dir", default="", help="Where to write trimmed copies (default: <input_dir>_trimmed)")
    ap.add_argument("--in_place", action="store_true", help="Overwrite the originals instead of writing a copy")
    ap.add_argument("--dry_run", action="store_true", help="Report what would change; write nothing")
    ap.add_argument("--max_gap", type=float, default=2.0, help="Silence gap (s) that ends the utterance (default: 2.0)")
    ap.add_argument("--pad", type=float, default=0.25, help="Silence (s) kept either side (default: 0.25)")
    ap.add_argument("--drop_db", type=float, default=30.0, help="dB below the loud parts counted as silence (default: 30)")
    ap.add_argument("--min_seg", type=float, default=0.10, help="Ignore speech blips shorter than this (default: 0.10)")
    ap.add_argument("--warn_frac", type=float, default=0.5, help="Warn when a file loses more than this fraction")
    args = ap.parse_args()

    in_root = Path(args.input_dir)
    if not in_root.is_dir():
        sys.exit(f"[Trim] Not a directory: {in_root}")

    if args.in_place:
        out_root = in_root
    else:
        out_root = Path(args.output_dir) if args.output_dir else in_root.parent / f"{in_root.name}_trimmed"
    if args.in_place and args.dry_run:
        print("[Trim] --dry_run set: nothing will be written.", file=sys.stderr)

    wavs = sorted(in_root.rglob("*.wav"))
    if not wavs:
        sys.exit(f"[Trim] No wavs under {in_root}")

    print(f"[Trim] {len(wavs)} files | {in_root} -> {out_root}{' (DRY RUN)' if args.dry_run else ''}", file=sys.stderr)

    total_before = total_after = 0.0
    changed, empty, warned = [], [], []

    for wav in wavs:
        x, sr = sf.read(str(wav), dtype="float32")
        mono = x.mean(axis=1) if x.ndim > 1 else x
        before = len(mono) / sr
        total_before += before

        bounds = trim_bounds(mono, sr, args)
        if bounds is None:
            empty.append((wav, before))
            total_after += before
            keep = x  # leave silent files untouched rather than producing a 0-length wav
        else:
            s, e = bounds
            keep = x[int(s * sr) : int(e * sr)]
            after = len(keep) / sr
            total_after += after
            if before - after > 0.05:
                changed.append((wav, before, after))
                if after < before * (1 - args.warn_frac) and before - after > 2.0:
                    warned.append((wav, before, after))

        if not args.dry_run:
            dest = out_root / wav.relative_to(in_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dest), keep, sr)

    if not args.dry_run and not args.in_place:
        for extra in in_root.rglob("transcripts.txt"):
            dest = out_root / extra.relative_to(in_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(extra, dest)

    changed.sort(key=lambda r: -(r[1] - r[2]))
    print(f"\n[Trim] Trimmed {len(changed)}/{len(wavs)} files (biggest cuts first):", file=sys.stderr)
    for wav, b, a in changed[:30]:
        print(f"    {b:>7.2f}s -> {a:>6.2f}s  (-{b-a:>6.2f}s)  {wav.relative_to(in_root)}", file=sys.stderr)
    if len(changed) > 30:
        print(f"    ... {len(changed)-30} more", file=sys.stderr)

    if warned:
        print(f"\n[Trim] CHECK THESE — lost >{args.warn_frac:.0%} of the file:", file=sys.stderr)
        for wav, b, a in warned:
            print(f"    {b:>7.2f}s -> {a:>6.2f}s  {wav.relative_to(in_root)}", file=sys.stderr)
    if empty:
        print(f"\n[Trim] No speech detected (left untouched):", file=sys.stderr)
        for wav, b in empty:
            print(f"    {b:>7.2f}s  {wav.relative_to(in_root)}", file=sys.stderr)

    print(
        f"\n[Trim] Total {total_before/60:.1f} min -> {total_after/60:.1f} min "
        f"({100*(total_before-total_after)/total_before:.1f}% removed)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
