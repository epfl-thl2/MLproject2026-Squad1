"""Makes the spoken cues in data/voices/<lang>/<CUE>.wav with Microsoft neural voices (needs internet once).

  python make_voices.py              English and Swedish
  python make_voices.py --lang sv    only Swedish

Left cues are a bit louder in the left ear, right cues in the right.
"""
import argparse
import asyncio
import tempfile
import wave
from pathlib import Path

import edge_tts
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = {
    "en": ("en-US-JennyNeural", {"HARD_LEFT": "hard left", "LEFT": "left", "RIGHT": "right", "HARD_RIGHT": "hard right"}),
    "sv": ("sv-SE-SofieNeural", {"HARD_LEFT": "skarp vänster", "LEFT": "vänster", "RIGHT": "höger",
                                 "HARD_RIGHT": "skarp höger"}),
}
PAN = {"HARD_LEFT": (1, 0.35), "LEFT": (1, 0.5), "RIGHT": (0.5, 1), "HARD_RIGHT": (0.35, 1)}  # (left, right) volume


def trim(a, rate):
    """Cut the silence before and after the word, with very short fades so it doesn't click."""
    loud = np.flatnonzero(np.abs(a) > 0.03 * np.abs(a).max())
    a = a[max(loud[0] - rate // 100, 0): loud[-1] + rate // 20]
    fade = np.linspace(0, 1, rate // 200)
    a[:len(fade)] *= fade
    a[-len(fade):] *= fade[::-1]
    return a


def write_wav(path, left, right, rate):
    stereo = (np.c_[left, right] * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(stereo.tobytes())


async def make(lang, rate):
    """Download, trim and pan the 4 cue words of one language."""
    voice, words = LANGUAGES[lang]
    out = ROOT / "data" / "voices" / lang
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for cue, text in words.items():
            mp3 = Path(tmp) / f"{cue}.mp3"
            await edge_tts.Communicate(text, voice, rate=rate).save(str(mp3))
            a, sr = sf.read(mp3)
            a = trim(a, sr)
            a *= 0.8 / np.abs(a).max()
            left, right = PAN.get(cue, (1, 1))
            write_wav(out / f"{cue}.wav", a * left, a * right, sr)
    print(f"voices written to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    ap.add_argument("--rate", default="+15%")
    args = ap.parse_args()
    for lang in args.lang:
        asyncio.run(make(lang, args.rate))


if __name__ == "__main__":
    main()
