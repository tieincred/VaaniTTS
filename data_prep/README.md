# `data_prep/` — Indic manifest pipeline

Turns audio + transcripts into the JSONL manifests `scripts/train_voxcpm_finetune.py`
consumes. Full walkthrough, config reference and troubleshooting:
[../README_INDIC_FINETUNING.md](../README_INDIC_FINETUNING.md).

| Script | Does |
| --- | --- |
| `build_manifest.py` | one manifest per corpus: pairs audio with text, header-only durations, NFC normalization, duration/length filters, same-speaker `ref_audio` assignment |
| `merge_manifests.py` | merges corpora and renumbers `dataset_id` **contiguously from 0** (the trainer indexes a dataset embedding of size `max(dataset_id)+1`); per-source caps and weights |
| `validate_manifest.py` | audits before you spend GPU hours: missing/unreadable audio, wrong-script transcripts, non-NFC text, id gaps, duplicates, duration mismatches; `--write-clean` splits clean/rejected |
| `split_manifest.py` | train/val split, stratified by language/corpus so small languages actually appear in val |

Run them in that order:

```bash
python data_prep/build_manifest.py --root /workspace/voxcpmIndicData/IndicTTS \
    --out manifests/IndicTTS.jsonl --dataset-id 0 --min-dur 1.0 --max-dur 25.0 --ref-frac 0.35
python data_prep/merge_manifests.py manifests/*.jsonl --id-by source --out manifests/merged.jsonl
python data_prep/validate_manifest.py --manifest manifests/merged.jsonl \
    --expect-sample-rate 16000 --write-clean
python data_prep/split_manifest.py --manifest manifests/merged.clean.jsonl \
    --stratify-by language --val-size 2000 --min-val-per-group 20
```

Every script takes `--help`. Requires `soundfile` for non-wav formats and fast duration
reads (`uv pip install soundfile`); `tqdm` is optional.
