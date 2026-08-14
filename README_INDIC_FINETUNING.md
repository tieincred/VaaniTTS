# Fine-tuning VoxCPM on Indic languages

End-to-end guide for this fork: raw audio + transcripts → manifest → training run →
evaluated checkpoint, for the 12 languages we target (Hindi, Bengali, Marathi, Tamil,
Telugu, Kannada, Malayalam, Gujarati, Punjabi, Odia, Urdu, English/code-switched).

Everything referenced here lives in two folders:

| Folder      | What's in it |
| ----------- | ------------ |
| `data_prep/` | manifest building, merging, validation, train/val splitting |
| `scripts/`   | training, inference, evaluation, post-processing |

Read [Choosing LoRA vs full](#1-choose-lora-or-full-fine-tune) first — it decides most of
the rest.

---

## Contents

1. [Choose LoRA or full fine-tune](#1-choose-lora-or-full-fine-tune)
2. [Data preparation](#2-data-preparation)
3. [Manifest schema](#3-manifest-schema)
4. [Configuration](#4-configuration)
5. [Launch training](#5-launch-training)
6. [Monitor a run](#6-monitor-a-run)
7. [Inference on a checkpoint](#7-inference-on-a-checkpoint)
8. [Evaluate: hallucination, runaway, truncation](#8-evaluate-hallucination-runaway-truncation)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Choose LoRA or full fine-tune

| | **LoRA** | **Full (SFT)** |
| --- | --- | --- |
| Data | 5 min – 50 h | 100 h+ |
| Trainable params | ~0.1–1% | all non-VAE weights |
| GPU memory | fits a 24 GB card | 48 GB+, or `optimizer_type: adamw8bit` |
| Forgets other languages | no (adapter is removable) | yes, at LR > ~3e-5 |
| Good for | one speaker, one accent, one domain, style | adding a script/phonology the base model reads badly |
| Config | `conf/indic/voxcpm2_indic_lora.yaml` | `conf/indic/voxcpm2_indic_full.yaml` |

Rule of thumb for this fork: **anything speaker- or language-specific starts as LoRA.**
Only reach for a full fine-tune when LoRA plateaus with obvious pronunciation errors
(wrong vowel length, mis-read conjuncts, Urdu read as Hindi) across many speakers — that
is a backbone-level gap, not something an adapter fixes.

The base model version matters too. `pretrained_path` is auto-detected from
`config.json` → `architecture`, so a v1 (`VoxCPM-0.5B`), v1.5 or v2 checkpoint all work;
the configs under `conf/` are grouped per version, and the rate defaults differ
(v1 encoder 16 kHz, v1.5 44.1 kHz, v2 16 kHz encoder / 48 kHz decoder).

---

## 2. Data preparation

Two supported input layouts:

**Layout A — `transcripts.txt` per directory** (what our Indic corpora use):

```
/workspace/voxcpmIndicData/IndicTTS/
├── Marathi/
│   ├── 01.wav  02.wav  ...
│   └── transcripts.txt        # "01.wav<TAB>नमस्कार, तुम्ही कसे आहात?"
└── Tamil/
    ├── ...
    └── transcripts.txt
```

**Layout B — one text per line + numbered wavs** (single-speaker TTS dumps):

```
kavya_texts_unique.txt         # line i  ->  wavs/kavya_000i.wav
wavs/kavya_0001.wav ...
```

### 2.1 Build one manifest per corpus

```bash
# Layout A — language comes from the directory name
python data_prep/build_manifest.py \
    --root /workspace/voxcpmIndicData/IndicTTS \
    --out  /workspace/manifests/IndicTTS.jsonl \
    --dataset-id 0 \
    --min-dur 1.0 --max-dur 25.0 \
    --ref-frac 0.35            # 35% of clips get a same-speaker ref_audio (voice cloning)

# Layout B — single speaker
python data_prep/build_manifest.py \
    --text-file /workspace/kavya_gen/kavya_texts_unique.txt \
    --wav-dir   /workspace/kavya_gen/wavs \
    --wav-pattern 'kavya_{i:04d}.wav' \
    --lang Hindi --speaker kavya \
    --out /workspace/manifests/kavya.jsonl \
    --ref-frac 0.4
```

What it does beyond pairing files:

- **Durations from headers only** (`soundfile.info`) — no decoding, so a million clips take
  seconds. Written to the manifest, which is what lets the trainer skip a full decode pass
  later.
- **NFC normalization** (`--unicode-norm`, default NFC). Indic scripts encode the same
  grapheme composed *and* decomposed; two spellings of one word tokenize differently and
  split the learning signal. Normalize here, and use the same form at inference.
- **Duration/length filtering** — `--max-dur` is a memory setting as much as a quality one:
  attention in the diffusion estimator is quadratic in frames, so a handful of 60 s clips
  can OOM an otherwise comfortable run.
- **`--ref-frac` reference assignment inside a group** (`--ref-group`, default: the clip's
  own directory). A Tamil clip never gets a Marathi reference. Also writes `ref_duration`.
- Per-language clip/hour table at the end.

### 2.2 Merge corpora and assign `dataset_id`

```bash
python data_prep/merge_manifests.py \
    /workspace/manifests/IndicTTS.jsonl \
    /workspace/manifests/IndicVoices-R.jsonl \
    /workspace/manifests/Rasa.jsonl \
    /workspace/manifests/OpenSLR.jsonl \
    /workspace/manifests/urdu_tts_corpus.jsonl \
    --id-by source \
    --cap-hours 400 \
    --weight urdu_tts_corpus.jsonl=2 \
    --out /workspace/manifests/merged.jsonl
```

`dataset_id` is **not** cosmetic: the trainer computes `dataset_cnt = max(dataset_id) + 1`
and the packer builds a dataset embedding table of exactly that size, indexed by id. Ids
must therefore be **contiguous from 0** — `merge_manifests.py` renumbers and prints the
mapping.

`--id-by source` (default) gives each corpus its own id, so the embedding absorbs per-corpus
recording conditions — mic, room, codec, loudness. That is what you want for mixed-quality
Indic data: studio IndicTTS and scraped podcast audio stop fighting each other. Use
`--id-by language` only when your corpora are uniform in quality.

Balancing: `--cap N` / `--cap-hours H` cap per id; `--weight FILE=k` repeats (k>1) or
subsamples (k<1) a source. Under-resourced languages (Odia, Punjabi) usually need
`--weight`; a single dominant corpus usually needs `--cap-hours`.

### 2.3 Validate before burning GPU hours

```bash
python data_prep/validate_manifest.py \
    --manifest /workspace/manifests/merged.jsonl \
    --expect-sample-rate 16000 --check-ref-audio --write-clean
```

Catches, in one pass, the failures that otherwise surface hours into a run: missing or
unreadable audio, empty/control-character text, non-NFC text, **transcripts in the wrong
script** (a Tamil transcript labelled Hindi — checked per Unicode block, with code-switched
Latin allowed), non-contiguous `dataset_id`, duplicate paths, manifest durations that
disagree with the files.

Categories prefixed `WARN` do not reject an entry. Sample-rate mismatch is one of them: the
dataloader casts the audio column to `datasets.Audio(sampling_rate=...)`, which resamples on
decode and downmixes stereo, so a 48 kHz corpus trains correctly against
`sample_rate: 16000` — it just costs dataloader CPU (raise `num_workers`, or pre-resample
once). Clips *below* the target rate are the ones to act on: upsampling adds no bandwidth
back.

`--write-clean` splits the manifest into `.clean.jsonl` / `.rejected.jsonl`. Train on the
clean one.

It also prints the patched-frame percentiles for your corpus, which is what you use to pick
`max_batch_tokens` (see §4).

### 2.4 Split train/val

```bash
python data_prep/split_manifest.py \
    --manifest /workspace/manifests/merged.clean.jsonl \
    --stratify-by language --val-size 2000 --min-val-per-group 20 \
    --out-dir /workspace/manifests
```

Stratify. With a plain random split a 0.5%-share language can land zero val clips, and then
val loss says nothing about it. Prefer `--val-size` over a ratio on large corpora: every
`valid_interval` the trainer runs the *entire* val loader and then generates audio, so an
oversized val set quietly costs minutes of GPU per validation.

Writes `train.jsonl` and `val.jsonl`.

---

## 3. Manifest schema

One JSON object per line:

```json
{"audio": "/abs/path/clip.wav", "text": "नमस्कार, तुम्ही कसे आहात?", "duration": 1.96,
 "dataset_id": 0, "language": "Marathi", "speaker": "kavya",
 "ref_audio": "/abs/path/other_clip.wav", "ref_duration": 6.1}
```

| Field | Required | Purpose |
| --- | --- | --- |
| `audio` | **yes** | path to the clip; any rate/format soundfile reads (resampled on load) |
| `text` | **yes** | target transcript, NFC-normalized |
| `duration` | no, but always write it | lets the `max_batch_tokens` filter estimate lengths from the manifest instead of decoding every clip — hours → seconds on a large corpus |
| `dataset_id` | no (defaults to 0) | per-corpus embedding index; **contiguous from 0** |
| `ref_audio` | no | reference clip for the voice-cloning objective |
| `ref_duration` | no | same speed win as `duration`, for the reference |
| `language`, `speaker` | no | ignored by the trainer; used by `split_manifest.py` and `validate_manifest.py` |

Extra fields are harmless — the dataloader only reads the ones above. Keys must be present
consistently enough for `datasets` to infer one schema; missing values become `null`.

---

## 4. Configuration

Start from `conf/indic/voxcpm2_indic_lora.yaml` or `conf/indic/voxcpm2_indic_full.yaml`.
Both are commented per key; the non-obvious ones:

**`sample_rate` must equal the AudioVAE encoder rate** or the trainer aborts at startup with
an assert. 16000 for v1 and v2 encoders, 44100 for v1.5. `out_sample_rate` is only used for
TensorBoard audio previews.

**`num_iters` is the loop bound; `max_steps` only sets the cosine-decay horizon.** They are
separate parameters and nothing forces them to agree. `max_steps > num_iters` stops training
mid-decay at a still-high LR; `max_steps < num_iters` trains the tail at ~0 LR. Keep them
equal unless you want that.

**`max_batch_tokens` drops samples, it does not truncate them.** A sample survives if
`text_tokens + ceil(duration × vae_fps / patch_size) + overhead ≤ max_batch_tokens // batch_size`.
Silently. Compare it against the frame percentiles `validate_manifest.py` prints; if p99 is
above the cap you are training on a truncated corpus without being told. Note also that this
caps the *patched* sequence while the diffusion estimator runs on unpatched VAE frames
(~`patch_size`× longer, quadratic attention), so it under-predicts peak memory by roughly
`patch_size²` — treat it as a corpus filter, not an OOM guarantee. The estimate is cached
next to the manifest (`.<stem>_lengths_cache_<hash>.json`) and invalidated by manifest
mtime/size, so re-runs skip it.

**`stop_pos_weight` is the runaway/babble lever.** The stop target is one positive frame per
sequence, so at ~30 patches "stop here" is ~3% of the stop gradient and the head drifts
toward "keep going" — generation continues past the sentence until a length cap. Raising
`lambdas["loss/stop"]` does *not* fix this: it scales positives and negatives together and
leaves the ratio untouched. `stop_pos_weight` up-weights the positive class only. 1.0 = off;
start near (median patches)/3, then watch val `loss/stop` **and** the truncation rate,
because the opposite failure is cutting words off early.

**`optimizer_type: adamw8bit`** (needs `uv pip install bitsandbytes`) cuts optimizer state
~4× with all parameters still trainable. For a ~2.3B full fine-tune, fp32 AdamW state alone
is ~18 GB — usually what saturates a 48 GB card before a single batch runs.

**`batch_size` small + `grad_accum_steps` large.** Indic corpora are long-tailed in clip
length and batches are padded, so one 25 s clip sets the cost of the whole batch. Effective
batch = `batch_size × grad_accum_steps × world_size`.

---

## 5. Launch training

```bash
# LoRA, single GPU
python scripts/train_voxcpm_finetune.py --config_path conf/indic/voxcpm2_indic_lora.yaml

# Full fine-tune
python scripts/train_voxcpm_finetune.py --config_path conf/indic/voxcpm2_indic_full.yaml

# Multi-GPU (torchrun; the Accelerator picks up rank/world_size)
torchrun --nproc_per_node=4 scripts/train_voxcpm_finetune.py \
    --config_path conf/indic/voxcpm2_indic_full.yaml

# Override a single key without editing the YAML
python scripts/train_voxcpm_finetune.py --config_path conf/indic/voxcpm2_indic_lora.yaml \
    --learning_rate 5e-5
```

Long runs: use `tmux`/`nohup`. `SIGTERM`/`SIGINT` are trapped and **checkpoint before
exiting**, so `Ctrl-C` loses at most the current step. Restarting with the same `save_path`
resumes from `latest/` automatically (model + optimizer + scheduler + step).

Checkpoints land in `save_path/step_XXXXXXX/`, plus a `latest/` copy:

- **LoRA** → `lora_weights.safetensors` + `lora_config.json` (records the base model path,
  so `distribute: true` + `hf_model_id` is what you want when publishing an adapter).
- **Full** → `model.safetensors` (VAE weights stripped) plus the tokenizer/VAE/config files
  copied from `pretrained_path`, i.e. a directly loadable model directory.

---

## 6. Monitor a run

```bash
tensorboard --logdir /workspace/logs/indic_lora --port 6006
tail -f /workspace/checkpoints/indic_lora/train_setup_rank0.log   # setup, checkpoint I/O, OOM context
```

| Signal | Where | Reading it |
| --- | --- | --- |
| `loss/diff` | TB / console | the acoustic objective; the one that should keep falling |
| `loss/stop` | TB / console | EOS head. Falling too fast on an imbalanced corpus means "never stop" |
| `grad_norm` | console | spikes → a bad clip got through; `max_grad_norm: 1.0` contains it |
| `epoch` | console | fractional epochs over the corpus, all GPUs counted |
| `steps_per_sec` / `samples_per_sec` | console | drops → dataloader-bound; raise `num_workers` |
| `gpu_alloc` / `step_peak_reserved` | console | logged pre-training too: if the baseline is already near capacity, no `batch_size` change will save the run |
| val audio | TB → Audio tab | generated every `valid_interval` from real val texts — the fastest read on whether an Indic script is being pronounced at all |

Validation samples matter more than val loss here. Loss won't tell you that Urdu is being
read with Hindi phonology; listening for ten seconds will.

---

## 7. Inference on a checkpoint

```bash
# Full fine-tune
python scripts/test_voxcpm_ft_infer.py \
    --ckpt_dir /workspace/checkpoints/indic_full/step_0010000 \
    --text "नमस्कार, तुम्ही कसे आहात?" --output out.wav

# LoRA (base path + adapter config read from lora_config.json)
python scripts/test_voxcpm_lora_infer.py \
    --lora_ckpt /workspace/checkpoints/indic_lora/step_0004000 \
    --text "நான் நன்றாக இருக்கிறேன்." --output out.wav

# Voice cloning — pass the reference and its transcript
python scripts/test_voxcpm_lora_infer.py \
    --lora_ckpt /workspace/checkpoints/indic_lora/step_0004000 \
    --text "..." --prompt_audio voxrefsIndic/marathi_agri_m.*.wav \
    --prompt_text "भात आणि ऊस ही पिके ..." --seed 42 --output clone.wav
```

Per-language reference voices and their transcripts live in `voxrefsIndic/`
(`transcripts.txt`, `filename<TAB>text`). Apply the **same** Unicode normalization at
inference that `build_manifest.py` applied to the training text — otherwise you are feeding
the model spellings it never saw.

Bulk generation across all 12 languages: `scripts/generate_multilingual_samples.py`
(its `SENTENCES` dict is the shared per-language sentence set) and
`scripts/generate_voice_clone.py`.

---

## 8. Evaluate: hallucination, runaway, truncation

A checkpoint that sounds fine on five sentences can still fail a few percent of the time,
and those failures are what reach production. Measure them:

```bash
# all 12 languages x shortest sentences x N runs; splits over-long clips into
# SILENT (trimmable dead air) vs BABBLE (loud hallucination, must be regenerated)
python scripts/halluc_sweep_indic.py \
    --ckpt_dir /workspace/checkpoints/indic_full/step_0010000 --trim off --workers 2
```

The distinction drives the fix: silent runaways are a post-processing problem,
babble is a model problem (→ `stop_pos_weight`, more/cleaner data for that language).
Short sentences are where runaways concentrate, which is why the sweep defaults to the
shortest lines per language.

`VoxCPM.generate()` already guards itself (`retry_badcase=True` caps length and regenerates
up to 3×), so run the sweep with the guard **off** to see the raw model failure rate and
**on** to see what a caller experiences. Serving stacks without that guard need their own.

Trim silent tails from a directory of generations:

```bash
python scripts/trim_silence.py --input_dir /workspace/ft_samples1160k --dry_run
python scripts/trim_silence.py --input_dir /workspace/ft_samples1160k \
    --output_dir /workspace/ft_samples1160k_trimmed
```

---

## 9. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `AssertionError: sample_rate mismatch ... AudioVAE encoder expects N` | set `sample_rate: N` in the config; it describes the model, not your files |
| `TypeError: train() got an unexpected keyword argument` | the YAML is splatted into `train()`; every key must be a real parameter — delete the stray one |
| CUDA OOM before step 1 | optimizer state, not batch size. `optimizer_type: adamw8bit`, or switch to LoRA. The pre-training `gpu_alloc` line tells you the baseline |
| CUDA OOM mid-run, randomly | a long clip. Lower `--max-dur` at manifest build, or `max_batch_tokens`; remember the `patch_size²` under-estimate |
| Fewer training samples than the manifest has | the `max_batch_tokens` length filter dropped the tail — it logs the count; compare with `validate_manifest.py` percentiles |
| Startup spends a long time "Estimating sample lengths" | first run only, then cached next to the manifest. Always write `duration`/`ref_duration` — without them it decodes every clip |
| `IndexError` in the dataset embedding | non-contiguous `dataset_id`; re-run `merge_manifests.py --id-by source` |
| Generations run to the length cap | runaway. `scripts/halluc_sweep_indic.py` to split silent vs babble → `trim_silence.py` or `stop_pos_weight` |
| Words cut off at the end | too much `stop_pos_weight`, or truncated training clips (check `--max-dur` and the token filter) |
| Wrong-language pronunciation | wrong-script transcripts (`validate_manifest.py` flags them), or mixed Unicode normalization |
| Other languages degrade after a full fine-tune | LR too high (use ≤1e-5) or corpus too narrow — this is what LoRA avoids |
| `steps_per_sec` far below expectations | dataloader-bound: on-the-fly resampling from 48 kHz. Raise `num_workers`, or pre-resample the corpus |
| Slow, huge validations | val set too large; `--val-size 2000` and raise `valid_interval` |

---

## Quick reference

```bash
# per corpus
python data_prep/build_manifest.py --root <corpus_dir> --out manifests/<name>.jsonl \
    --dataset-id 0 --min-dur 1.0 --max-dur 25.0 --ref-frac 0.35
# merge + renumber
python data_prep/merge_manifests.py manifests/*.jsonl --id-by source --out manifests/merged.jsonl
# audit
python data_prep/validate_manifest.py --manifest manifests/merged.jsonl \
    --expect-sample-rate 16000 --write-clean
# split
python data_prep/split_manifest.py --manifest manifests/merged.clean.jsonl \
    --stratify-by language --val-size 2000 --min-val-per-group 20
# train
python scripts/train_voxcpm_finetune.py --config_path conf/indic/voxcpm2_indic_lora.yaml
# evaluate
python scripts/halluc_sweep_indic.py --ckpt_dir <ckpt> --trim off
```
