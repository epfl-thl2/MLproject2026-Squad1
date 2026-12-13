"""Speaks the direction cue in the voice of your character.

  --live <dir>   screenshots from lua/assist.lua while you play (scripts/assist.ps1 sets this up)
  --race <dir>   a recorded race from data/processed, played back in real time (to try it out)
  --sim          for the simulated blind player in bot.lua: no sound, every answer goes to <dir>/cue.txt
"""
import argparse
import time
import winsound
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import direction_model as dm
from make_voices import CHARACTERS

ROOT = Path(__file__).resolve().parents[1]
SIDE = {"HARD_LEFT": -2, "LEFT": -1, "STRAIGHT": 0, "RIGHT": 1, "HARD_RIGHT": 2}


def live_frames(folder):
    last = None
    while True:
        try:
            text = (folder / "latest.txt").read_text()
            frame, char, name = text.split()
            if text.endswith("\n") and frame != last:
                img = dm.load_image(folder / name)
                last = frame
                yield int(frame), int(char), img
                continue
        except (OSError, ValueError):
            pass
        time.sleep(0.002)


def race_frames(folder):
    tel = pd.read_csv(folder / "telemetry.csv", usecols=["frame", "image", "p0_char"]).dropna()
    for frame, image, char in tel.itertuples(index=False):
        start = time.time()
        yield frame, int(char), dm.load_image(folder / image)
        time.sleep(max(0.0, 4 / 60 - (time.time() - start)))


class Cues:
    """Decides when to speak: only turns that last `hold` seconds, once per turn,
    with a reminder every `again` seconds while the turn is still needed."""

    def __init__(self, hold=0.3, gap=1.0, again=2.0):
        self.hold, self.gap, self.again = hold, gap, again
        self.cue, self.since = "STRAIGHT", 0.0
        self.said, self.seen, self.when = "STRAIGHT", -99.0, -99.0

    def update(self, cue, t):
        if cue != self.cue:
            if SIDE[self.cue] * SIDE[self.said] > 0:
                self.seen = t
            self.cue, self.since = cue, t
        side, said = SIDE[cue], SIDE[self.said]
        if side == 0 or t - self.since < self.hold:
            return None
        # back to the announced side after a short break: still the same turn
        same_turn = side * said > 0 and self.since - self.seen < self.gap
        if same_turn and abs(side) <= abs(said) and t - self.when < self.again:
            return None
        self.said, self.seen, self.when = cue, t, t
        return cue


def play(voices, cue, char):
    name = CHARACTERS.get(char, CHARACTERS[0])[0]
    winsound.PlaySound(str(voices / name / f"{cue}.wav"), winsound.SND_FILENAME | winsound.SND_ASYNC)


def answer(folder, frame, cue, spoken):
    for _ in range(100):
        try:
            (folder / "cue.txt").write_text(f"{frame} {cue} {spoken or '-'}\n")
            return
        except PermissionError:
            time.sleep(0.001)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", type=Path)
    src.add_argument("--race", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "direction.pt")
    ap.add_argument("--voices", type=Path, default=ROOT / "data" / "voices")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--mode", choices=["argmax", "cost", "angle", "blend"],
                    help="cue decision to use instead of the one stored in the model")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dm.load(args.model, device)
    decision = {**model.decision, **({"mode": args.mode} if args.mode else {})}
    cues = Cues(decision["hold"], decision["gap"], decision["again"])
    screens = deque(maxlen=dm.STEP // 4 + 1)
    probs = deque(maxlen=3)
    angles = deque(maxlen=3)
    last_frame = None
    print(f"assistant ready (cue decision: {decision['mode']}, temperature {decision['T']:.2f})")

    for frame, char, img in live_frames(args.live) if args.live else race_frames(args.race):
        if last_frame is not None and not 0 < frame - last_frame <= dm.STEP:
            screens.clear()
            probs.clear()
            angles.clear()
        last_frame = frame
        screens.append(torch.from_numpy(img[None]).to(device))
        with torch.no_grad():
            p, a = model.outputs(dm.to_input(screens[-1], screens[0]), decision["T"])
        probs.append(p[0].cpu().numpy())
        angles.append(float(a[0]))
        now = dm.CLASSES[int(dm.decide(np.mean(probs, 0), np.mean(angles), decision))]
        cue = cues.update(now, frame / 60)
        if args.sim:
            answer(args.live, frame, now, cue)
        elif cue:
            play(args.voices, cue, char)
            print(f"frame {frame}: {cue}", flush=True)


if __name__ == "__main__":
    main()
