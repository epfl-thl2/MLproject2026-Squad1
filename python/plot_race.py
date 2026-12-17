"""Plots to check the racing-line labels by eye.

py python/plot_race.py race data/processed/<race> [-o race.png]
py python/plot_race.py sheet data/dataset/index.csv [-o sheet.png] [-n 30]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import racing_line as rl
from build_dataset import classify
from quality import quality_flags, road_surfaces

LABEL_COLORS = {"HARD_LEFT": "#1f3fbf", "LEFT": "#5fa8ff", "STRAIGHT": "#999999",
                "RIGHT": "#ffa040", "HARD_RIGHT": "#d62020"}
QUALITY_COLORS = {"clean": "#c8dcf0", "off_line": "#9467bd", "off_road": "#8c564b", "stopped": "#bcbd22",
                  "reversing": "#e377c2", "spin": "#ff7f0e", "wall_hit": "#d62728", "crash": "#17becf", "stuck": "#7f7f7f",
                  "respawn": "#000000"}


def plot_race(race_dir, out_png, horizon=1.5, every_s=2):
    """Map of one race: CPU laps, racing line(s), our path coloured by quality, and a cue arrow every 2 s."""
    df = pd.read_csv(race_dir / "telemetry.csv", low_memory=False)
    df = df.dropna(subset=["p0_x", "p0_z"]).reset_index(drop=True)
    line = rl.build_line(df)
    lab = rl.label_race(df, line, horizon)
    quality = quality_flags(df, lab["line_lat"].to_numpy(), line["lat_p95"], road_surfaces(df))
    x, z = df["p0_x"].to_numpy(float), df["p0_z"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(10, 10))
    for l in rl.cpu_laps(df):
        ax.plot(l["x"], l["z"], color="#e6e6e6", lw=0.6, zorder=1)
    for r, ls in zip(line["routes"], ["-", "--", ":", "-."] * 3):
        ax.plot(np.r_[r["x"], r["x"][0]], np.r_[r["z"], r["z"][0]], color="black", lw=1.2, ls=ls, zorder=2)
    for q, c in QUALITY_COLORS.items():
        m = (quality == q).to_numpy()
        if m.any():
            ax.scatter(x[m], z[m], s=2 if q == "clean" else 6, color=c, label=q, zorder=3)

    tx, tz = lab["line_tx"].to_numpy(), lab["line_tz"].to_numpy()
    labels = classify(lab["cue_angle"].to_numpy(), 8, 35)
    for t in range(0, len(df), every_s * rl.FPS):
        ax.annotate("", (tx[t], tz[t]), (x[t], z[t]), zorder=4,
                    arrowprops=dict(arrowstyle="->", color=LABEL_COLORS.get(labels[t], "k"), lw=1.2))
    ax.scatter(line["x"][0], line["z"][0], marker="s", color="green", s=40, zorder=5, label="line start")

    ax.set_aspect("equal")
    ax.invert_yaxis()   # with z pointing down the map is not mirrored: right turns look like right turns
    ax.legend(loc="upper right", fontsize=8, markerscale=3)
    ax.set_title(f"{race_dir.name}\nline {line['length']:.0f} units, lap {line['lap_time'] / rl.FPS:.1f} s, "
                 f"{len(line['routes'])} route(s), CPU spread p95 {line['lat_p95']:.0f}", fontsize=10)
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def contact_sheet(index_csv, out_png, n=30, cols=6, seed=0):
    """Grid of n dataset screenshots with their label, angle and quality written under each."""
    df = pd.read_csv(index_csv)
    df = df[df["image"].map(lambda p: Path(p).exists())]
    # some frames of every quality flag, the rest random
    picks = []
    if "quality" in df:
        for _, g in df[df["quality"] != "clean"].groupby("quality"):
            picks.append(g.sample(min(len(g), 3), random_state=seed))
    picks.append(df.sample(max(0, n - sum(len(p) for p in picks)), random_state=seed))
    sel = pd.concat(picks).head(n)

    w, h, cap = 240, 180, 30
    rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (_, r) in enumerate(sel.iterrows()):
        x0, y0 = (k % cols) * w, (k // cols) * (h + cap)
        with Image.open(r["image"]) as im:
            sheet.paste(im.convert("RGB").resize((w, h)), (x0, y0))
        text = f"{r['label']}"
        if "cue_angle" in r:
            text += f"  {r['cue_angle']:+.0f} deg\n{r['quality']}"
        draw.text((x0 + 4, y0 + h + 2), text, fill="black")
    sheet.save(out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("race")
    a.add_argument("race_dir", type=Path)
    a.add_argument("-o", "--out", type=Path)
    a.add_argument("--horizon", type=float, default=1.5)
    b = sub.add_parser("sheet")
    b.add_argument("index_csv", type=Path)
    b.add_argument("-o", "--out", type=Path, default=Path("contact_sheet.png"))
    b.add_argument("-n", type=int, default=30)
    args = ap.parse_args()

    if args.cmd == "race":
        out = args.out or Path(args.race_dir.name + ".png")
        plot_race(args.race_dir, out, args.horizon)
    else:
        out = args.out
        contact_sheet(args.index_csv, out, args.n)
    print(out)


if __name__ == "__main__":
    main()
