"""Makes the spoken cues in data/voices/<CUE>.wav with a Microsoft neural voice (needs internet once).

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
WORDS = {"HARD_LEFT": "hard left", "LEFT": "left", "RIGHT": "right", "HARD_RIGHT": "hard right"}
PAN = {"HARD_LEFT": (1, 0.35), "LEFT": (1, 0.5), "RIGHT": (0.5, 1), "HARD_RIGHT": (0.35, 1)}


def trim(a, rate):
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


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="en-US-JennyNeural")
    ap.add_argument("--rate", default="+15%")
    args = ap.parse_args()

    out = ROOT / "data" / "voices"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for cue, text in WORDS.items():
            mp3 = Path(tmp) / f"{cue}.mp3"
            await edge_tts.Communicate(text, args.voice, rate=args.rate).save(str(mp3))
            a, rate = sf.read(mp3)
            a = trim(a, rate)
            a *= 0.8 / np.abs(a).max()
            left, right = PAN[cue]
            write_wav(out / f"{cue}.wav", a * left, a * right, rate)
    print(f"voices written to {out}")


if __name__ == "__main__":
    asyncio.run(main())
