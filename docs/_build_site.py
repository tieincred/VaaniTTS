#!/usr/bin/env python3
"""Build docs/index.html from SAMPLE_SCRIPTS.md so Indic text stays clean."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).with_name("SAMPLE_SCRIPTS.md")
OUT = Path(__file__).with_name("index.html")

NATIVE = {
    "hi": "Hindi",
    "bn": "Bengali",
    "mr": "Marathi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "or": "Odia",
    "ur": "Urdu",
    "en": "English",
}

# Native headings stored as JSON unicode escapes to avoid editor corruption.
NATIVE_U = {
    "hi": "\u0939\u093f\u0928\u094d\u0926\u0940",
    "bn": "\u09ac\u09be\u0982\u09b2\u09be",
    "mr": "\u092e\u0930\u093e\u0920\u0940",
    "ta": "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd",
    "te": "\u0c24\u0c46\u0c32\u0c41\u0c17\u0c41",
    "kn": "\u0c95\u0ca8\u0ccd\u0ca8\u0ca1",
    "ml": "\u0d2e\u0d32\u0d2f\u0d3e\u0d33\u0d02",
    "gu": "\u0a97\u0ac1\u0a9c\u0ab0\u0abe\u0aa4\u0ac0",
    "pa": "\u0a2a\u0a70\u0a1c\u0a3e\u0a2c\u0a40",
    "or": "\u0b13\u0b21\u0b3c\u0b3f\u0b06",
    "ur": "\u0627\u0631\u062f\u0648",
    "en": "English",
}


def parse_scripts(text: str):
    langs = []
    blocks = re.split(r"\n## ", text)
    for block in blocks[1:]:
        head, _, rest = block.partition("\n")
        m = re.search(r"`(\w+)`", head)
        if not m:
            continue
        code = m.group(1)
        s = re.findall(r"^\d+\.\s+(.+)$", rest, re.M)
        if len(s) < 2:
            continue
        langs.append(
            {
                "code": code,
                "native": NATIVE_U.get(code, NATIVE[code]),
                "en": NATIVE[code],
                "s1": s[0].strip(),
                "s2": s[1].strip(),
            }
        )
    return langs


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VoxCPM2 Indic</title>
  <meta name="description" content="VoxCPM2 fine-tuned for 12 Indic languages. 48 kHz." />
  <style>
    :root { --ink:#12202a; --teal:#0f6e68; --cream:#fbf7f0; --gold:#e8c57a; --muted:#5c574f; --line:#e4dcce; --soft:#c9d8d4; }
    * { box-sizing: border-box; }
    body { margin:0; font-family:"Avenir Next","Helvetica Neue",Arial,sans-serif; background:var(--cream); color:var(--ink); line-height:1.55; }
    a { color:var(--teal); }
    header { background:var(--ink); color:var(--cream); padding:56px 24px 48px; }
    .wrap { max-width:1040px; margin:0 auto; }
    .kicker { letter-spacing:.16em; font-size:12px; color:var(--gold); text-transform:uppercase; }
    h1 { font-size:clamp(36px,6vw,56px); margin:10px 0 8px; font-weight:700; }
    .lede { color:var(--soft); font-size:18px; max-width:38em; }
    .pills { display:flex; flex-wrap:wrap; gap:10px; margin-top:28px; }
    .pill { background:rgba(255,255,255,.08); border-radius:8px; padding:10px 14px; min-width:120px; }
    .pill span { display:block; color:var(--soft); font-size:12px; }
    .pill b { font-size:18px; }
    nav { margin-top:28px; display:flex; gap:12px; flex-wrap:wrap; }
    nav a { color:var(--ink); background:var(--gold); text-decoration:none; padding:10px 14px; border-radius:8px; font-weight:600; font-size:14px; }
    nav a.ghost { background:transparent; color:var(--cream); border:1px solid rgba(255,255,255,.2); }
    h2 { font-size:26px; margin:0 0 8px; }
    section { padding:56px 24px; }
    section.alt { background:#fff; }
    .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:16px; margin-top:24px; }
    .card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px; }
    section.alt .card { background:var(--cream); }
    .card h3 { margin:0 0 4px; font-size:20px; }
    .card .en { color:var(--muted); font-size:13px; margin-bottom:12px; }
    .line { font-size:14px; margin:10px 0 6px; }
    audio { width:100%; margin-top:4px; }
    .soon { font-size:12px; color:var(--muted); background:#fff; border:1px dashed var(--line); border-radius:8px; padding:10px; }
    footer { background:var(--ink); color:var(--soft); padding:28px 24px; font-size:13px; }
    footer a { color:var(--gold); }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <div class="kicker">Fine-tune</div>
      <h1>VoxCPM2 Indic</h1>
      <p class="lede">VoxCPM2 trained on 12 Indic languages. Native script in, 48&nbsp;kHz out. No language tag.</p>
      <div class="pills">
        <div class="pill"><span>Languages</span><b>12</b></div>
        <div class="pill"><span>Base</span><b>VoxCPM2</b></div>
        <div class="pill"><span>Output</span><b>48 kHz</b></div>
        <div class="pill"><span>License</span><b>Apache 2.0</b></div>
      </div>
      <nav>
        <a href="https://huggingface.co/TieIncred/VoxCPM2-Indic">Model card</a>
        <a class="ghost" href="https://github.com/tieincred/VoxCPM2-Indic">Training code</a>
      </nav>
    </div>
  </header>
  <main>
    <section>
      <div class="wrap">
        <h2>Listen</h2>
        <p>Same two sentences in every language, cloned from the reference clip on each card.</p>
        <div class="grid" id="langs"></div>
      </div>
    </section>
    <section class="alt">
      <div class="wrap">
        <h2>What you get</h2>
        <div class="grid">
          <div class="card"><h3>Model</h3><p><code>TieIncred/VoxCPM2-Indic</code> — full fine-tune. Voice cloning and 48&nbsp;kHz decode.</p></div>
          <div class="card"><h3>Code</h3><p>Manifests, train/val split, LoRA or full SFT, hallucination checks, and multilingual sample generation.</p></div>
          <div class="card"><h3>Use it for</h3><p>Voice bots, accessibility, education, and local-language media. Not for impersonation without consent.</p></div>
        </div>
      </div>
    </section>
  </main>
  <footer>
    <div class="wrap">
      VoxCPM2 Indic · Tausif Iqbal and collaborators · Apache 2.0<br />
      Base model: <a href="https://github.com/OpenBMB/VoxCPM">OpenBMB VoxCPM2</a>.
    </div>
  </footer>
  <script>
    const LANGS = __LANGS__;
    const REF_EXT = {mr: "mp3"};
    const root = document.getElementById("langs");
    LANGS.forEach((L) => {
      const card = document.createElement("article");
      card.className = "card";
      card.innerHTML = "<h3>" + L.native + "</h3><div class='en'>" + L.en + "</div>";
      const refWrap = document.createElement("div");
      refWrap.innerHTML = "<div class='line'>Reference</div>";
      const refAudio = document.createElement("audio");
      refAudio.controls = true;
      refAudio.preload = "none";
      refAudio.src = "refs/" + L.code + "." + (REF_EXT[L.code] || "wav");
      refAudio.addEventListener("error", () => {
        const box = document.createElement("div");
        box.className = "soon";
        box.textContent = "reference missing";
        refAudio.replaceWith(box);
      });
      refWrap.appendChild(refAudio);
      card.appendChild(refWrap);
      [1, 2].forEach((n) => {
        const src = "samples/" + L.code + "_0" + n + ".wav";
        const text = n === 1 ? L.s1 : L.s2;
        const wrap = document.createElement("div");
        wrap.innerHTML = "<div class='line'>" + n + ". " + text + "</div>";
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "none";
        audio.src = src;
        audio.addEventListener("error", () => {
          const box = document.createElement("div");
          box.className = "soon";
          box.textContent = L.code + "_0" + n + ".wav — add this file to docs/samples/";
          audio.replaceWith(box);
        });
        wrap.appendChild(audio);
        card.appendChild(wrap);
      });
      root.appendChild(card);
    });
  </script>
</body>
</html>
"""


def main():
    langs = parse_scripts(SCRIPTS.read_text(encoding="utf-8"))
    html = HTML.replace("__LANGS__", json.dumps(langs, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    print("wrote", OUT, "langs", [x["code"] for x in langs])


if __name__ == "__main__":
    main()
