"""Live co-driver, model side: watches the screenshots lua/live.lua saves,
predicts the coming turn and says it out loud. Run from live.ps1.

py python/live.py data/models/<run> --dir data/live [--smooth 4] [--min-prob 0.5] [--quiet]
"""
import argparse
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import load_model
from train import CLASSES, load_image, to_tensor

SAY = {"HARD_LEFT": "hard left", "LEFT": "left", "RIGHT": "right", "HARD_RIGHT": "hard right"}


def speaker():
    """pyttsx3 blocks while talking, so it gets its own thread; old calls are dropped."""
    q = queue.Queue()

    def run():
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 220)
        while True:
            text = q.get()
            while not q.empty():      # only the newest call matters
                text = q.get()
            engine.say(text)
            engine.runAndWait()

    threading.Thread(target=run, daemon=True).start()
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--dir", type=Path, required=True, help="folder shared with live.lua")
    ap.add_argument("--smooth", type=int, default=4, help="average the last k predictions")
    ap.add_argument("--min-prob", type=float, default=0.5, help="only speak when this confident")
    ap.add_argument("--hold", type=int, default=2, help="a call must win this many frames in a row")
    ap.add_argument("--cooldown", type=float, default=1.2, help="seconds between two spoken calls")
    ap.add_argument("--quiet", action="store_true", help="no voice, only the on-screen text")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(args.model_dir, device)
    size = (cfg["width"], cfg["height"])
    shot, pred_file = args.dir / "frame.png", args.dir / "pred.txt"
    say = None if args.quiet else speaker()
    print(f"model {args.model_dir.name} on {device}, waiting for {shot} ... (Ctrl+C to stop)")

    recent, last_mtime = [], 0.0
    current, streak, last_said, last_spoken_at = None, 0, None, 0.0
    while True:
        try:
            mtime = shot.stat().st_mtime
            if mtime == last_mtime:
                time.sleep(0.01)
                continue
            img = load_image(shot, size)
            last_mtime = mtime
        except (OSError, ValueError, SyntaxError):
            time.sleep(0.01)      # file is being replaced, try again
            continue

        with torch.no_grad():
            p = torch.softmax(model(to_tensor(img)[None].to(device)), 1)[0].cpu().numpy()
        recent = (recent + [p])[-args.smooth:]
        avg = np.mean(recent, 0)
        k = int(avg.argmax())
        label, prob = CLASSES[k], float(avg[k])
        streak = streak + 1 if label == current else 1
        current = label
        pred_file.write_text(f"{label} {prob:.0%}\n")

        # speak a turn once when it becomes the stable call; STRAIGHT re-arms it
        now = time.time()
        if label == "STRAIGHT" and streak >= args.hold:
            last_said = None
        elif (label in SAY and prob >= args.min_prob and streak >= args.hold
              and label != last_said and now - last_spoken_at >= args.cooldown):
            print(f"{time.strftime('%H:%M:%S')}  {SAY[label]:<10} ({prob:.0%})")
            if say:
                say.put(SAY[label])
            last_said, last_spoken_at = label, now


if __name__ == "__main__":
    main()
