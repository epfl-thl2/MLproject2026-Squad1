"""Speaks the direction cue.

  --retroarch <dir>  screenshots (saved by RetroArch into <dir>) and game memory from RetroArch (start.py)
  --live <dir>       screenshots from lua/assist.lua in BizHawk (scripts/assist.ps1)
  --race <dir>       a recorded race from data/processed, played back in real time (to try it out)
  --sim              for the simulated blind player in bot.lua: no sound, every answer goes to <dir>/cue.txt
"""
import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf
from PIL import Image

import mk64
from retroarch import RetroArch, Screenshots

ROOT = Path(__file__).resolve().parents[1]
SIDE = {"HARD_LEFT": -2, "LEFT": -1, "STRAIGHT": 0, "RIGHT": 1, "HARD_RIGHT": 2}


class Model:
    """direction.onnx runs on onnxruntime (no PyTorch needed), direction.pt on PyTorch."""

    def __init__(self, path):
        if path.suffix == ".onnx":
            import onnxruntime as ort
            # one thread is plenty (~12 ms per screen); by default onnxruntime keeps every core
            # busy-waiting, which slows the emulator down
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            meta = self.session.get_modelmeta().custom_metadata_map
            self.classes = meta["classes"].split(",")
            self.size = tuple(int(v) for v in meta["size"].split("x"))
            self.step = int(meta["step"])
        else:
            import torch
            import direction_model as dm
            self.torch, self.dm = torch, dm
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.net = dm.load(path, self.device)
            self.classes, self.size, self.step = dm.CLASSES, dm.SIZE, dm.STEP

    def __call__(self, now, before):
        """Probabilities of the 5 cues for two prepared screens."""
        if hasattr(self, "session"):
            return self.session.run(None, {"now": now[None], "before": before[None]})[0][0]
        x = [self.torch.from_numpy(a[None]).to(self.device) for a in (now, before)]
        with self.torch.no_grad():
            return self.net.probs(self.dm.to_input(*x))[0].float().cpu().numpy()

    def prepare(self, img):
        # RetroArch screenshots are bigger than BizHawk's 320x240: shrink them the same way first
        if img.size != (320, 240):
            img = img.resize((320, 240), Image.BILINEAR)
        return np.array(img.convert("RGB").resize(self.size, Image.BILINEAR))


def retroarch_frames(folder, model):
    """(time, screen) pairs from RetroArch, only while a race is on and not paused."""
    ra = RetroArch()
    shots = Screenshots(ra, folder)
    was_racing, karts, moved = None, None, 0.0
    while True:
        try:
            players = [mk64.read_player(ra, i) for i in range(3)]
        except OSError:
            time.sleep(0.5)    # RetroArch not started yet, or loading
            continue
        # paused (in the game or in RetroArch): the race goes on, but no kart moves
        now = time.monotonic()
        where = [(p["x"], p["z"]) for p in players]
        if where != karts:
            karts, moved = where, now
        racing = mk64.racing(players[0]) and now - moved < 0.2
        if racing != was_racing:
            shots.clear()
            was_racing = racing
        if not racing:
            time.sleep(0.1)
            continue
        img = shots.poll()
        if img is None:
            time.sleep(0.005)
            continue
        yield time.monotonic(), model.prepare(img)


def live_frames(folder, model):
    """(time, screen) pairs from BizHawk: lua/assist.lua writes latest.txt after each screenshot."""
    last = None
    while True:
        try:
            text = (folder / "latest.txt").read_text()
            frame, char, name = text.split()
            # no newline yet = the file is still being written
            if text.endswith("\n") and frame != last:
                img = model.prepare(Image.open(folder / name))
                last = frame
                yield int(frame) / 60, img
                continue
        except (OSError, ValueError):
            pass
        time.sleep(0.002)


def race_frames(folder, model):
    """(time, screen) pairs from a recorded race, at the speed it was played."""
    tel = pd.read_csv(folder / "telemetry.csv", usecols=["frame", "image"]).dropna()
    for frame, image in tel.itertuples(index=False):
        start = time.time()
        yield frame / 60, model.prepare(Image.open(folder / image))
        time.sleep(max(0.0, 4 / 60 - (time.time() - start)))


class Cues:
    """Decides when to speak: only turns that last `hold` seconds, once per turn,
    with a reminder every `again` seconds while the turn is still needed."""

    def __init__(self, hold=0.0, gap=1.0, again=2.0):
        self.hold, self.gap, self.again = hold, gap, again
        self.cue, self.since = "STRAIGHT", 0.0
        self.said, self.seen, self.when = "STRAIGHT", -99.0, -99.0

    def update(self, cue, t):
        """Feed the model's cue at time t (seconds); returns the cue to speak, or None."""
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


class Voice:
    """Keeps one audio stream open: opening a new one for every cue takes ~0.3 s on Windows."""

    def __init__(self, folder):
        files = {f.stem: sf.read(f, dtype="float32", always_2d=True) for f in folder.glob("*.wav")}
        if not files:
            raise SystemExit(f"no voice files in {folder}: run python/make_voices.py")
        rate = next(iter(files.values()))[1]
        self.sounds = {cue: data for cue, (data, _) in files.items()}
        self.current = None
        self.waiting = deque(maxlen=1)    # only the newest cue waits
        try:
            self.stream = sd.OutputStream(samplerate=rate, channels=2, dtype="float32", latency="low",
                                          callback=self._fill)
        except sd.PortAudioError as e:
            raise SystemExit(f"no speakers or headphones found ({e})")
        self.stream.start()

    def _fill(self, out, frames, time_info, status):
        # called by the sound card for each small block of audio: silence, or the next part of the word
        out.fill(0)
        if self.current is None and self.waiting:
            self.current = [self.sounds[self.waiting.popleft()], 0]
        cur = self.current
        if cur is None:
            return
        data, pos = cur
        chunk = data[pos:pos + frames]
        out[:len(chunk)] = chunk
        cur[1] = pos + frames
        if cur[1] >= len(data):
            self.current = None

    def say(self, cue):
        self.waiting.append(cue)    # starts when the word being spoken is over: words are never cut off


def predictions(frames, model):
    """(time, screen) -> (time, class), smoothed over 0.15 s like at 15 screens per second."""
    screens, recent = deque(), deque()
    for t, img in frames:
        # a gap (pause, new race) starts over, so screens of different moments are never mixed
        if screens and not 0 < t - screens[-1][0] < 0.5:
            screens.clear()
            recent.clear()
        screens.append((t, img))
        while screens[0][0] < t - 0.5:
            screens.popleft()
        # second screen: the one closest to `step` frames earlier
        before = min(screens, key=lambda s: abs(t - s[0] - model.step / 60))[1]
        recent.append((t, model(img, before)))
        while recent[0][0] < t - 0.15:
            recent.popleft()
        yield t, model.classes[int(np.mean([p for _, p in recent], 0).argmax())]


def answer(folder, frame, cue, spoken):
    """--sim: write the answer for bot.lua (retried while bot.lua has the file open)."""
    for _ in range(100):
        try:
            (folder / "cue.txt").write_text(f"{frame} {cue} {spoken or '-'}\n")
            return
        except PermissionError:
            time.sleep(0.001)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--retroarch", type=Path)
    src.add_argument("--live", type=Path)
    src.add_argument("--race", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--sim", action="store_true")
    args = ap.parse_args()

    if args.model is None:
        onnx = ROOT / "models" / "direction.onnx"
        args.model = onnx if onnx.exists() else onnx.with_suffix(".pt")
    model = Model(args.model)
    voice = None if args.sim else Voice(ROOT / "data" / "voices" / args.lang)
    cues = Cues()
    print("assistant ready", flush=True)

    if args.retroarch:
        frames = retroarch_frames(args.retroarch, model)
    elif args.live:
        frames = live_frames(args.live, model)
    else:
        frames = race_frames(args.race, model)

    for t, now in predictions(frames, model):
        cue = cues.update(now, t)
        if args.sim:
            answer(args.live, round(t * 60), now, cue)
        elif cue:
            voice.say(cue)
            print(f"{t:8.2f}s  {cue}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
