#!/usr/bin/env python3
"""Merge per-corpus manifests into one training manifest, renumbering dataset_id.

Why renumbering matters: the trainer sets

    dataset_cnt = max(dataset_id) + 1

and the packer builds a dataset embedding table of exactly that size, indexed by
dataset_id. So the ids in the merged manifest must be **contiguous integers starting at
0** -- ids like {0, 3, 7} silently allocate unused rows, and any id >= dataset_cnt would
index out of range. This script assigns them for you and reports the mapping.

Typical Indic pipeline:

    # one manifest per corpus (each built with build_manifest.py)
    python data_prep/merge_manifests.py \
        manifests/IndicTTS.jsonl manifests/IndicVoices-R.jsonl manifests/Rasa.jsonl \
        manifests/OpenSLR.jsonl manifests/urdu_tts_corpus.jsonl \
        --id-by source --out manifests/merged.jsonl

    python data_prep/split_manifest.py --manifest manifests/merged.jsonl \
        --stratify-by language --val-size 2000 --out-dir manifests

--id-by controls what dataset_id means, which is a modelling choice:

  source    one id per input file (default). The embedding then absorbs per-corpus
            recording conditions -- mic, room, codec, loudness -- so the model is free to
            learn "this is IndicTTS studio audio" separately from "this is scraped
            podcast audio". This is what you want for mixed-quality Indic corpora.
  language  one id per `language` field. Use when your corpora are homogeneous in
            recording quality but you want a per-language channel.
  keep      trust the ids already in the files; the script only validates contiguity.

Balancing: --cap N caps clips per id (random subsample), --cap-hours H caps by audio
hours, and --weight FILE=k repeats a source k times (k may be fractional, e.g. 0.5 to
halve it). Both caps apply before weighting.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{lineno}: invalid JSON ({e})")
    return rows


def parse_weights(specs, manifests):
    """--weight IndicTTS.jsonl=0.5 -> {resolved_path: 0.5}; accepts basename or full path."""
    by_name = {Path(m).name: Path(m) for m in manifests}
    weights = {}
    for spec in specs or []:
        name, _, value = spec.rpartition("=")
        if not name:
            sys.exit(f"bad --weight {spec!r}, expected FILE=FACTOR")
        try:
            factor = float(value)
        except ValueError:
            sys.exit(f"bad --weight {spec!r}: {value!r} is not a number")
        if factor < 0:
            sys.exit(f"bad --weight {spec!r}: factor must be >= 0")
        target = by_name.get(Path(name).name)
        if target is None:
            sys.exit(f"--weight {spec!r}: {name} is not one of the input manifests")
        weights[str(target)] = factor
    return weights


def apply_weight(rows, factor, rng):
    """Repeat rows `factor` times; the fractional part is a random subsample."""
    if factor == 1.0:
        return rows
    whole, frac = int(factor), factor - int(factor)
    out = rows * whole
    if frac > 0:
        out += rng.sample(rows, int(round(len(rows) * frac)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="+", help="input JSONL manifests")
    ap.add_argument("--id-by", default="source", choices=["source", "language", "keep"],
                    help="what dataset_id should encode (default: source = one id per input file)")
    ap.add_argument("--out", required=True, help="output merged JSONL")
    ap.add_argument("--cap", type=int, default=0, help="max clips per dataset_id (0 = no cap)")
    ap.add_argument("--cap-hours", type=float, default=0.0,
                    help="max audio hours per dataset_id (0 = no cap; requires `duration`)")
    ap.add_argument("--weight", action="append", metavar="FILE=FACTOR",
                    help="repeat (>1) or subsample (<1) a source, e.g. --weight Rasa.jsonl=2")
    ap.add_argument("--no-shuffle", action="store_true",
                    help="keep source order (default: shuffle, so a resumed run's first steps aren't all one corpus)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    weights = parse_weights(args.weight, args.manifests)

    # --- load, tag with the grouping key ----------------------------------- #
    groups = defaultdict(list)   # key -> rows
    per_source = {}              # path -> (n_rows, hours)
    for m in args.manifests:
        path = Path(m)
        if not path.exists():
            sys.exit(f"no such manifest: {path}")
        rows = load_jsonl(path)
        if not rows:
            print(f"warning: {path} is empty, skipping", file=sys.stderr)
            continue
        missing = [k for k in ("audio", "text") if k not in rows[0]]
        if missing:
            sys.exit(f"{path}: entries lack required key(s) {missing}; the trainer needs 'audio' and 'text'")

        rows = apply_weight(rows, weights.get(str(path), 1.0), rng)
        per_source[str(path)] = (len(rows), sum(r.get("duration", 0.0) for r in rows) / 3600)

        if args.id_by == "source":
            groups[path.stem].extend(rows)
        elif args.id_by == "language":
            for r in rows:
                groups[r.get("language", "unknown")].append(r)
        else:
            for r in rows:
                if "dataset_id" not in r:
                    sys.exit(f"{path}: --id-by keep needs a dataset_id on every entry")
                groups[int(r["dataset_id"])].append(r)

    if not groups:
        sys.exit("nothing to merge")

    # --- cap ---------------------------------------------------------------- #
    for key, rows in groups.items():
        if args.cap and len(rows) > args.cap:
            groups[key] = rng.sample(rows, args.cap)
            print(f"cap: {key} {len(rows)} -> {args.cap} clips")
        if args.cap_hours:
            budget, kept = args.cap_hours * 3600, []
            shuffled = groups[key][:]
            rng.shuffle(shuffled)
            for r in shuffled:
                d = r.get("duration")
                if d is None:
                    sys.exit("--cap-hours needs a `duration` on every entry (build_manifest.py writes one)")
                if budget - d < 0:
                    break
                budget -= d
                kept.append(r)
            if len(kept) < len(groups[key]):
                print(f"cap-hours: {key} {len(groups[key])} -> {len(kept)} clips ({args.cap_hours} h)")
            groups[key] = kept

    # --- assign contiguous ids ---------------------------------------------- #
    ordered_keys = sorted(groups, key=lambda k: (isinstance(k, str), k))
    id_map = {key: i for i, key in enumerate(ordered_keys)}
    merged = []
    for key in ordered_keys:
        for r in groups[key]:
            r["dataset_id"] = id_map[key]
            merged.append(r)

    if not args.no_shuffle:
        rng.shuffle(merged)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- report -------------------------------------------------------------- #
    print(f"\n{'source':<44}{'clips':>10}{'hours':>9}")
    for path, (n, hours) in per_source.items():
        print(f"{Path(path).name:<44}{n:>10}{hours:>9.2f}")

    print(f"\ndataset_id map (--id-by {args.id_by}), contiguous 0..{len(id_map) - 1}:")
    print(f"{'id':<5}{'key':<44}{'clips':>10}{'hours':>9}")
    for key in ordered_keys:
        rows = groups[key]
        hours = sum(r.get("duration", 0.0) for r in rows) / 3600
        print(f"{id_map[key]:<5}{str(key):<44}{len(rows):>10}{hours:>9.2f}")

    langs = Counter(r.get("language", "unknown") for r in merged)
    if len(langs) > 1:
        lang_hours = defaultdict(float)
        for r in merged:
            lang_hours[r.get("language", "unknown")] += r.get("duration", 0.0)
        print(f"\n{'language':<20}{'clips':>10}{'hours':>9}{'share':>8}")
        total_h = sum(lang_hours.values()) or 1.0
        for lang, n in langs.most_common():
            print(f"{lang:<20}{n:>10}{lang_hours[lang] / 3600:>9.2f}{100 * lang_hours[lang] / total_h:>7.1f}%")

    total_hours = sum(r.get("duration", 0.0) for r in merged) / 3600
    n_ref = sum(1 for r in merged if r.get("ref_audio"))
    print(f"\nmerged: {len(merged)} clips | {total_hours:.2f} h | dataset_cnt={len(id_map)} "
          f"| with ref_audio: {n_ref} ({100 * n_ref / max(1, len(merged)):.0f}%)")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
