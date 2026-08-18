# VaaniTTS

Open-source **Indic text-to-speech** for 12 languages. Fine-tuned from [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM). Apache 2.0.

**Hindi · Bengali · Marathi · Tamil · Telugu · Kannada · Malayalam · Gujarati · Punjabi · Odia · Urdu · English**

| | |
|---|---|
| **Model** | [voicing-ai/voicing-vocal-v4-indic](https://huggingface.co/voicing-ai/voicing-vocal-v4-indic) |
| **Samples** | [GitHub Pages](https://voicingai.github.io/indictts-finetune/) |
| **Training guide** | [README_INDIC_FINETUNING.md](./README_INDIC_FINETUNING.md) |
| **Upstream VoxCPM** | [README_UPSTREAM_VOXCPM.md](./README_UPSTREAM_VOXCPM.md) |
| **License** | Apache 2.0 |

No language tag at inference. Native script in, 48 kHz audio out. Voice cloning works if you pass a short reference clip and its transcript.

## Quick start

```python
from voxcpm import VoxCPM

model = VoxCPM.from_pretrained("voicing-ai/voicing-vocal-v4-indic")
wav = model.generate("नमस्कार, तुम्ही कसे आहात?")
```

Full fine-tune checkpoint:

```bash
python scripts/test_voxcpm_ft_infer.py \
    --ckpt_dir /path/to/voicing-vocal-v4-indic \
    --text "நான் நன்றாக இருக்கிறேன்." \
    --output out.wav
```

Voice cloning:

```bash
python scripts/test_voxcpm_ft_infer.py \
    --ckpt_dir /path/to/voicing-vocal-v4-indic \
    --text "..." \
    --prompt_audio ref.wav \
    --prompt_text "transcript of the reference" \
    --output clone.wav
```

## What is in this repo

| Path | Purpose |
|---|---|
| `data_prep/` | Build, merge, validate, and split manifests |
| `conf/indic/` | LoRA and full SFT configs for VoxCPM2 |
| `scripts/train_voxcpm_finetune.py` | Training entry point |
| `scripts/generate_multilingual_samples.py` | 12-language sample batch |
| `scripts/halluc_sweep_indic.py` | Runaway / hallucination checks |
| `docs/` | Public sample page (GitHub Pages) |

This is a VoxCPM2 fork. Data, Indic configs, evaluation, and the released checkpoint are from the VaaniTTS authors. Architecture and base weights are from OpenBMB.

## Training in one page

Full walkthrough: [README_INDIC_FINETUNING.md](./README_INDIC_FINETUNING.md)

```bash
# 1. Manifests
python data_prep/build_manifest.py --root /data/IndicTTS --out manifests/IndicTTS.jsonl --ref-frac 0.35
python data_prep/validate_manifest.py --manifest manifests/merged.jsonl --write-clean
python data_prep/split_manifest.py --manifest manifests/merged.clean.jsonl --stratify-by language --val-size 2000

# 2. Train (full SFT — this release)
python scripts/train_voxcpm_finetune.py --config_path conf/indic/voxcpm2_indic_full.yaml

# 3. Or LoRA for one speaker / one language
python scripts/train_voxcpm_finetune.py --config_path conf/indic/voxcpm2_indic_lora.yaml
```

The released Hub checkpoint is a **full** fine-tune, not a LoRA adapter.

## Sample scripts

Record or generate the two shared prompts in [docs/SAMPLE_SCRIPTS.md](./docs/SAMPLE_SCRIPTS.md). Name files `hi_01.wav`, `hi_02.wav`, … `en_02.wav` and put them in `docs/samples/`.

## Citation

If you use VaaniTTS, cite this release and VoxCPM2:

```bibtex
@misc{iqbal2026vaanitts,
  title={VaaniTTS: Open Indic Text-to-Speech},
  author={Iqbal, Tausif and collaborators},
  year={2026},
  howpublished={Hugging Face},
  url={https://huggingface.co/voicing-ai/voicing-vocal-v4-indic}
}
```

```bibtex
@article{voxcpm2026,
  title={VoxCPM2: Tokenizer-Free TTS for Multilingual Speech Generation},
  author={OpenBMB},
  year={2026},
  url={https://arxiv.org/abs/2606.06928}
}
```

## License

Apache 2.0. See [LICENSE](./LICENSE).
