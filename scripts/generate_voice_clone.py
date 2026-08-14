#!/usr/bin/env python3
"""
Generate speech from a VoxCPM checkpoint using voice cloning ONLY, with a
DIFFERENT reference voice (and prompt) per language.

Edit the VOICE_MAP dict below: each language points at its own reference wav
and that wav's transcript. When you run --languages, each language is cloned
from its own mapped voice in a single pass.

  python scripts/generate_voice_clone.py \
      --ckpt_dir /workspace/complete-trainingv1/step_0620000 \
      --output_dir /workspace/ft_samples620kVC \
      --languages Tamil Telugu Urdu

Override the map for a one-off single-voice run with --prompt_audio (+ optional
--prompt_text); that voice is then used for every language / custom text:

  python scripts/generate_voice_clone.py --ckpt_dir ... --output_dir ... \
      --prompt_audio voxrefsIndic/urdu_ref.wav --languages Urdu \
      --text "کوئی بھی جملہ۔"

Output layout mirrors generate_multilingual_samples.py:

    <output_dir>/<Language or "custom">/01.wav ... NN.wav + transcripts.txt
"""

import argparse
import sys
import time
from pathlib import Path

import soundfile as sf

from voxcpm.core import VoxCPM

# Reuse the exact same parallel test sentences as the multilingual script.
from generate_multilingual_samples import SENTENCES

# ---------------------------------------------------------------------------
# EDIT ME: per-language voice + prompt. Paths are relative to REF_DIR (or give
# an absolute path). "prompt_text" must be the exact transcript of the wav.
# Leave "prompt_text" as "" to auto-look it up from REF_DIR/transcripts.txt.
# ---------------------------------------------------------------------------
REF_DIR = Path("voxrefsIndic")

VOICE_MAP = {
    "Tamil": {
        "prompt_audio": "tag_01181_01746554482.wav",
        "prompt_text": "மணிரத்னத்தின் மௌனராகம் படத்தில் பெண் பார்க்க வரும் மோகன் வீட்டில் காத்திருக்க மழையில் உற்சாக நடனம் போடுவாரே ரேவதி",
    },
    "Telugu": {
        "prompt_audio": "telugu_general_f.a6035f4d308aeddaccce.wav",
        "prompt_text": "తండ్రిలాగానే,తను కూడా,సంస్కృత పండితుణ్ని కావాలనే కోరికతో,ఫిరోజ్,జయపూర్లోని రాష్ట్రీయ సంస్కృత సంస్థాన్ లో,చదువు పూర్తి చేసుకుని, అక్కడ,మూడేళ్లు ఫ్యాకల్టీగా పనిచేశాడు.",
    },
    "Kannada": {
        "prompt_audio": "Kannada_book_f.348eda00db728f327c5b.wav",
        "prompt_text": "ಅಧ್ಯಾಯ- 3 ಅನ್ಯರಾಷ್ಟ್ರಗಳೊಂದಿಗೆ ಭಾರತದ ಸಂಬಂಧ ಈ ಅಧ್ಯಾಯದಲ್ಲಿ ಕೆಳಗಿನ ಅಂಶಗಳನ್ನು ತಿಳಿಯುತ್ತೇವೆ.",
    },
    "Marathi": {
        "prompt_audio": "adam_mr_11.mp3",
        "prompt_text": "भात आणि ऊस ही पिके देशातील निम्म्याहून अधिक सिंचनाचे पाणी गिळंकृत करतात.",
    },
    "Gujarati": {
        "prompt_audio": "gujrati_ref.wav",
        "prompt_text": "આજે અમે બધા મિત્રો સાથે સુંદર બગીચામાં ફરીએ, હસીએ, વાતો કરીએ અને આનંદથી સમય પસાર કરીએ.",
    },
    "Urdu": {
        "prompt_audio": "urdu_ref.wav",
        "prompt_text": "آج ہم سب مل کر خوبصورت باغ میں خوشی سے گھومتے، باتیں کرتے اور وقت گزارتے ہیں۔",
    },
    "Malayalam": {
        "prompt_audio": "malayalam_ref.wav",
        "prompt_text": "ഇന്ന് ഞങ്ങൾ എല്ലാവരും മനോഹരമായ പാർക്കിൽ സന്തോഷത്തോടെ നടക്കുകയും സംസാരിക്കുകയും സമയം ആസ്വദിക്കുകയും ചെയ്യുന്നു.",
    },
    "Punjabi": {
        "prompt_audio": "PAN_F_HAPPY_00001.wav",
        "prompt_text": "ਮੈਨੂੰ ਰਾਹਤ ਮਿਲੀ ਕੀ ਪੁਸਤਕ ਵਿਕਰੇਤਾ ਮੇਰੀਆਂ ਪੁਰਾਣੀਆਂ ਕਿਤਾਬਾਂ ਖ਼ਰੀਦਣ ਵਿੱਚ ਦਿਲਚਸਪੀ ਰੱਖਦਾ ਸੀ। ਆਖ਼ਰਕਾਰ ਉਨ੍ਹਾਂ ਨੂੰ ਨਵੇਂ ਪਾਠਕ ਮਿਲਣਗੇ।",
    },
    "Odia": {
        "prompt_audio": "odia_ref.wav",
        "prompt_text": "ଆଜି ଆମେ ସମସ୍ତେ ସୁନ୍ଦର ଉଦ୍ୟାନରେ ଏକାଠି ବୁଲି ହସି କଥାହେଇ ଖୁସିରେ ସମୟ କାଟୁଛୁ।",
    },
    "Hindi": {
        "prompt_audio": "en_hi_ref.wav",
        "prompt_text": "Hello, मैं आपकी सहायता के लिए यहाँ हूँ। Let me first understand your concern, फिर हम इसका best solution ढूंढेंगे।",
    },
    "English": {
        "prompt_audio": "en_hi_ref.wav",
        "prompt_text": "Hello, मैं आपकी सहायता के लिए यहाँ हूँ। Let me first understand your concern, फिर हम इसका best solution ढूंढेंगे।",
    },
    "Bengali": {
        "prompt_audio": "reference_bn_nandini.wav",
        "prompt_text": "তো মূলত আমাকে এটা করতেই হবে। কতক্ষণ লাগে এটা করতে?",  
    }
}
# ---------------------------------------------------------------------------

def _resolve_ref(prompt_audio: str) -> Path:
    """Turn a VOICE_MAP entry / CLI value into a real path (REF_DIR-relative or absolute)."""
    p = Path(prompt_audio)
    if not p.is_absolute() and not p.exists():
        cand = REF_DIR / prompt_audio
        if cand.exists():
            return cand
    return p


def _lookup_transcript(prompt_audio: Path) -> str:
    """Fall back to REF_DIR/transcripts.txt when a map entry has an empty prompt_text."""
    tpath = prompt_audio.parent / "transcripts.txt"
    if not tpath.exists():
        return ""
    for line in tpath.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            name, text = line.split("\t", 1)
            if name.strip() == prompt_audio.name:
                return text.strip()
    return ""


def build_jobs(args):
    """Return a list of (group_name, sentences, prompt_audio: Path, prompt_text)."""
    jobs = []

    # A CLI --prompt_audio overrides the map: single voice for the whole run.
    cli_audio = _resolve_ref(args.prompt_audio) if args.prompt_audio else None
    cli_text = args.prompt_text or (_lookup_transcript(cli_audio) if cli_audio else "")

    def voice_for(lang):
        if cli_audio is not None:
            return cli_audio, cli_text
        entry = VOICE_MAP.get(lang)
        if not entry:
            raise SystemExit(f"[Clone] No VOICE_MAP entry for '{lang}'. Add one or pass --prompt_audio.")
        audio = _resolve_ref(entry["prompt_audio"])
        text = entry.get("prompt_text") or _lookup_transcript(audio)
        return audio, text

    if args.languages:
        for lang in args.languages:
            audio, text = voice_for(lang)
            jobs.append((lang, list(SENTENCES[lang]), audio, text))

    custom = list(args.text or [])
    if args.text_file:
        fp = Path(args.text_file)
        if not fp.exists():
            raise SystemExit(f"[Clone] --text_file not found: {fp}")
        custom += [ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if custom:
        if cli_audio is None:
            raise SystemExit("[Clone] --text/--text_file needs --prompt_audio (custom text has no mapped voice).")
        jobs.append((args.custom_label, custom, cli_audio, cli_text))

    if not jobs:
        raise SystemExit("[Clone] Nothing to generate. Pass --languages, --text, and/or --text_file.")

    # Validate refs/transcripts up front so we fail before loading the model.
    for group, _, audio, text in jobs:
        if not audio.exists():
            raise SystemExit(f"[Clone] Reference wav for '{group}' not found: {audio}")
        if not text:
            raise SystemExit(
                f"[Clone] No prompt_text for '{group}' ({audio.name}). "
                f"Fill VOICE_MAP or add it to {audio.parent / 'transcripts.txt'}."
            )
    return jobs


def parse_args():
    parser = argparse.ArgumentParser("Per-language voice-cloning generation from a VoxCPM checkpoint")
    parser.add_argument("--ckpt_dir", required=True, help="Checkpoint dir (pytorch_model/config/audiovae...)")
    parser.add_argument("--output_dir", default="clone_samples", help="Root output folder")
    parser.add_argument(
        "--languages",
        nargs="+",
        default=None,
        choices=sorted(SENTENCES.keys()),
        help="Languages to generate; each uses its own voice from VOICE_MAP",
    )
    parser.add_argument(
        "--prompt_audio",
        default="",
        help="Override VOICE_MAP with a single voice for the whole run (REF_DIR-relative or absolute)",
    )
    parser.add_argument("--prompt_text", default="", help="Transcript for --prompt_audio (else auto-looked-up)")
    parser.add_argument("--text", action="append", default=None, help="Custom sentence (repeatable); needs --prompt_audio")
    parser.add_argument("--text_file", default="", help="File of custom sentences, one per line; needs --prompt_audio")
    parser.add_argument("--custom_label", default="custom", help="Subfolder name for --text/--text_file output")
    parser.add_argument("--cfg_value", type=float, default=2.0, help="CFG scale (default: 2.0)")
    parser.add_argument("--inference_timesteps", type=int, default=10, help="Diffusion steps (default: 10)")
    parser.add_argument("--max_len", type=int, default=600, help="Max generation steps")
    parser.add_argument("--normalize", action="store_true", help="Enable text normalization")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    jobs = build_jobs(args)

    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)
        print(f"[Clone] Using seed: {args.seed}", file=sys.stderr)

    print(f"[Clone] Loading model: {args.ckpt_dir}", file=sys.stderr)
    model = VoxCPM.from_pretrained(hf_model_id=args.ckpt_dir, load_denoiser=False, optimize=True)
    sample_rate = model.tts_model.sample_rate

    out_root = Path(args.output_dir)
    total_start = time.perf_counter()
    n_ok, n_fail = 0, 0
    failures = []

    for group, sentences, prompt_audio, prompt_text in jobs:
        group_dir = out_root / group
        group_dir.mkdir(parents=True, exist_ok=True)
        transcript_lines = []
        print(
            f"\n[Clone] === {group} ({len(sentences)} sentences) | voice: {prompt_audio.name} ===",
            file=sys.stderr,
        )

        for i, text in enumerate(sentences, start=1):
            wav_name = f"{i:02d}.wav"
            out_path = group_dir / wav_name
            t0 = time.perf_counter()
            try:
                audio_np = model.generate(
                    text=text,
                    prompt_wav_path=str(prompt_audio),
                    prompt_text=prompt_text,
                    cfg_value=args.cfg_value,
                    inference_timesteps=args.inference_timesteps,
                    max_len=args.max_len,
                    normalize=args.normalize,
                    denoise=False,
                )
                sf.write(str(out_path), audio_np, sample_rate)
                dur = len(audio_np) / sample_rate
                print(
                    f"[Clone] {group}/{wav_name}: {dur:.2f}s audio in {time.perf_counter() - t0:.2f}s "
                    f"({len(text)} chars)",
                    file=sys.stderr,
                )
                transcript_lines.append(f"{wav_name}\t{text}")
                n_ok += 1
            except Exception as e:  # noqa: BLE001 - keep going, report at the end
                print(f"[Clone] FAILED {group}/{wav_name}: {e}", file=sys.stderr)
                failures.append(f"{group}/{wav_name}: {e}")
                n_fail += 1

        (group_dir / "transcripts.txt").write_text("\n".join(transcript_lines) + "\n", encoding="utf-8")

    print(
        f"\n[Clone] Done: {n_ok} generated, {n_fail} failed in {time.perf_counter() - total_start:.1f}s "
        f"-> {out_root.resolve()}",
        file=sys.stderr,
    )
    if failures:
        print("[Clone] Failures:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
