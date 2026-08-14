#!/usr/bin/env python3
"""Split a manifest into train/val.

Stratifies by default: with a plain random split, a 0.5%-share language can end up with
zero validation clips, so val loss (and the validation audio samples written to
TensorBoard) says nothing about it. `--stratify-by language` takes the val fraction out of
each language separately, and `--min-val-per-group` guarantees a floor per group.

    # 12-language Indic mix: fixed-size val set, every language represented
    python data_prep/split_manifest.py --manifest manifests/merged.jsonl \
        --stratify-by language --val-size 2000 --min-val-per-group 20 --out-dir manifests

    # small single-speaker set: 90/10 is right, 99/1 would leave ~5 val clips
    python data_prep/split_manifest.py --manifest manifests/kavya.jsonl --train-ratio 0.9

Val cost is not free: every `valid_interval` the trainer runs the whole val loader and
then generates audio for a few samples, which on a big val set is minutes of GPU time per
validation. A few thousand clips is plenty for a multi-million-clip corpus -- prefer
--val-size over a ratio once the corpus is large.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=None, help="input JSONL (default: manifest.jsonl next to this script)")
    ap.add_argument("--train-ratio", type=float, default=0.9,
                    help="fraction kept for training (default: 0.9). Ignored when --val-size is given.")
    ap.add_argument("--val-size", type=int, default=0,
                    help="absolute number of validation clips (overrides --train-ratio)")
    ap.add_argument("--stratify-by", default="none", choices=["none", "language", "dataset_id", "speaker"],
                    help="field to stratify the val split over (default: none)")
    ap.add_argument("--min-val-per-group", type=int, default=0,
                    help="with --stratify-by, guarantee at least this many val clips per group "
                         "(capped so no group loses more than half of its clips)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None, help="output directory (default: next to the input manifest)")
    ap.add_argument("--prefix", default="", help="prefix for the output filenames, e.g. 'indic_' -> indic_train.jsonl")
    args = ap.parse_args()

    manifest = Path(args.manifest) if args.manifest else SCRIPT_DIR / "manifest.jsonl"
    if not manifest.exists():
        sys.exit(f"no such manifest: {manifest}")
    out_dir = Path(args.out_dir) if args.out_dir else manifest.parent

    samples = []
    with open(manifest, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"{manifest}:{lineno}: invalid JSON ({e})")
    if not samples:
        sys.exit("manifest is empty")

    rng = random.Random(args.seed)
    rng.shuffle(samples)

    if args.stratify_by == "none":
        n_val = args.val_size if args.val_size else len(samples) - int(len(samples) * args.train_ratio)
        n_val = max(0, min(n_val, len(samples) - 1))
        val_samples, train_samples = samples[:n_val], samples[n_val:]
        group_report = None
    else:
        key = args.stratify_by
        groups = defaultdict(list)
        for s in samples:
            groups[s.get(key, "unknown")].append(s)

        val_frac = (args.val_size / len(samples)) if args.val_size else (1.0 - args.train_ratio)
        train_samples, val_samples, group_report = [], [], []
        for name in sorted(groups, key=lambda k: str(k)):
            rows = groups[name]
            n_val = int(round(len(rows) * val_frac))
            if args.min_val_per_group:
                n_val = max(n_val, min(args.min_val_per_group, len(rows) // 2))
            n_val = min(n_val, max(0, len(rows) - 1))  # never leave a group with no training data
            val_samples.extend(rows[:n_val])
            train_samples.extend(rows[n_val:])
            group_report.append((name, len(rows), n_val))
        rng.shuffle(train_samples)
        rng.shuffle(val_samples)

    train_path = out_dir / f"{args.prefix}train.jsonl"
    val_path = out_dir / f"{args.prefix}val.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((train_path, train_samples), (val_path, val_samples)):
        with open(path, "w", encoding="utf-8") as f:
            for s in rows:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    if group_report:
        print(f"{args.stratify_by:<22}{'clips':>10}{'val':>8}")
        for name, n, n_val in group_report:
            print(f"{str(name):<22}{n:>10}{n_val:>8}")
        print()

    train_h = sum(s.get("duration", 0.0) for s in train_samples) / 3600
    val_h = sum(s.get("duration", 0.0) for s in val_samples) / 3600
    print(f"total: {len(samples)} | train: {len(train_samples)} ({train_h:.2f} h) | val: {len(val_samples)} ({val_h:.2f} h)")
    print(f"-> {train_path}")
    print(f"-> {val_path}")


if __name__ == "__main__":
    main()
