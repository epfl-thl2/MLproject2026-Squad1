"""Converts a race's PNG frames to JPEG and updates telemetry.csv."""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image


def compress(race_dir, quality):
    """Returns how many frames were converted, and the size in MB before and after."""
    frames = race_dir / "frames"
    before = after = 0
    n = 0
    for png in sorted(frames.glob("*.png")):
        before += png.stat().st_size
        jpg = png.with_suffix(".jpg")
        with Image.open(png) as im:
            im.convert("RGB").save(jpg, "JPEG", quality=quality)
        after += jpg.stat().st_size
        png.unlink()
        n += 1
    csv = race_dir / "telemetry.csv"
    if n and csv.exists():
        df = pd.read_csv(csv, low_memory=False, keep_default_na=False, dtype=str)
        df["image"] = df["image"].str.replace(".png", ".jpg", regex=False)
        df.to_csv(csv, index=False)
    return n, before / 1e6, after / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("race_dirs", nargs="+", type=Path)
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()
    for d in args.race_dirs:
        n, b, a = compress(d, args.quality)
        if n:
            print(f"    compressed {n} frames: {b:.0f} MB -> {a:.0f} MB  ({d.name})")


if __name__ == "__main__":
    main()
