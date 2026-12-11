"""Makes the spoken cues in data/voices/<character>/<CUE>.wav with the Windows voices.

Each character gets its own pitch, and left cues are louder in the left ear (right cues in the right).
"""
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATE = 22050
# RAM character id: name, Windows voice, pitch
CHARACTERS = {
    0: ("mario", "David", 1.3),
    1: ("luigi", "David", 1.2),
    2: ("yoshi", "Zira", 1.6),
    3: ("toad", "Zira", 1.75),
    4: ("dk", "David", 0.75),
    5: ("wario", "David", 0.85),
    6: ("peach", "Zira", 1.15),
    7: ("bowser", "David", 0.7),
}
WORDS = {"HARD_LEFT": "hard left!", "LEFT": "left!", "STRAIGHT": "straight", "RIGHT": "right!", "HARD_RIGHT": "hard right!"}
PAN = {"HARD_LEFT": (1, 0.3), "LEFT": (1, 0.45), "STRAIGHT": (1, 1), "RIGHT": (0.45, 1), "HARD_RIGHT": (0.3, 1)}


def synthesize(folder):
    lines = ["Add-Type -AssemblyName System.Speech",
             "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
             "$s.Rate = 3",
             f"$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo({RATE}, 'Sixteen', 'Mono')"]
    for voice in {v for _, v, _ in CHARACTERS.values()}:
        lines.append(f"$s.SelectVoice('Microsoft {voice} Desktop')")
        for cue, text in WORDS.items():
            lines += [f"$s.SetOutputToWaveFile('{folder / f'{voice}_{cue}.wav'}', $f)", f"$s.Speak('{text}')"]
    lines.append("$s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", "\n".join(lines)], check=True)


def read_wav(path):
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
    loud = np.flatnonzero(np.abs(a) > 0.05 * np.abs(a).max())
    return a[max(loud[0] - 200, 0): loud[-1] + 2000]


def write_wav(path, left, right):
    stereo = np.clip(np.c_[left, right], -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(stereo.tobytes())


def main():
    out = ROOT / "data" / "voices"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        synthesize(tmp)
        for name, voice, pitch in CHARACTERS.values():
            (out / name).mkdir(parents=True, exist_ok=True)
            for cue in WORDS:
                a = read_wav(tmp / f"{voice}_{cue}.wav")
                # playing the samples faster raises the pitch, slower lowers it
                a = np.interp(np.arange(0, len(a) - 1, pitch), np.arange(len(a)), a)
                a *= 0.9 * 32767 / np.abs(a).max()
                left, right = PAN[cue]
                write_wav(out / name / f"{cue}.wav", a * left, a * right)
    print(f"voices written to {out}")


if __name__ == "__main__":
    main()
