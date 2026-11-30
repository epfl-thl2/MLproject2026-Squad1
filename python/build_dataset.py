"""Builds data/dataset/index.csv from the races in data/processed.

Each screenshot gets the heading change of player 1 (from RAM) a few seconds
later, and a label HARD_LEFT / LEFT / STRAIGHT / RIGHT / HARD_RIGHT.
Positive angle = right (sign is checked against the stick X axis).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FPS = 60
CLASSES = ["HARD_LEFT", "LEFT", "STRAIGHT", "RIGHT", "HARD_RIGHT"]
HORIZONS_S = [0.5, 1.0, 1.5, 2.0]


def heading(df, k):
    x = df["p0_x"].to_numpy(float)
    z = df["p0_z"].to_numpy(float)
    n = len(x)
    dx = np.full(n, np.nan)
    dz = np.full(n, np.nan)
    dx[k:n - k] = x[2 * k:] - x[:n - 2 * k]
    dz[k:n - k] = z[2 * k:] - z[:n - 2 * k]
    dist = np.hypot(dx, dz)
    ref = np.nanmedian(dist[dist > 0]) if np.any(dist > 0) else 1.0
    moving = np.nan_to_num(dist) > 0.15 * ref

    theta = np.arctan2(dz, dx)
    out = np.full(n, np.nan)
    # unwrap each moving stretch on its own
    idx = np.flatnonzero(moving)
    if idx.size:
        breaks = np.flatnonzero(np.diff(idx) > 1) + 1
        for seg in np.split(idx, breaks):
            out[seg] = np.unwrap(theta[seg])
    return out, moving


def delta(theta, start, length):
    # theta[t+start+length] - theta[t+start], in degrees
    n = len(theta)
    out = np.full(n, np.nan)
    a, b = start, start + length
    if b < n:
        out[: n - b] = theta[b:] - theta[a: n - b + a]
    return np.degrees(out)


def classify(deg, straight, hard):
    lab = np.full(deg.shape, "", dtype=object)
    lab[deg <= -hard] = "HARD_LEFT"
    lab[(deg > -hard) & (deg <= -straight)] = "LEFT"
    lab[np.abs(deg) < straight] = "STRAIGHT"
    lab[(deg >= straight) & (deg < hard)] = "RIGHT"
    lab[deg >= hard] = "HARD_RIGHT"
    lab[np.isnan(deg)] = ""
    return lab


def stick_column(df):
    cols = [c for c in df.columns if c.startswith("in_") and "X_Axis" in c]
    return cols[0] if cols else None


def load_race(race_dir, args):
    csv = race_dir / "telemetry.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv, low_memory=False)
    meta = json.loads((race_dir / "meta.json").read_text(encoding="utf-8-sig")) \
        if (race_dir / "meta.json").exists() else {}
    # only player 1 is needed here
    df = df[[c for c in df.columns if not (c[:1] == "p" and c[1:2] in "1234567" and c[2:3] == "_")]]
    df = df.dropna(subset=["p0_x", "p0_z"]).reset_index(drop=True).copy()
    if len(df) < FPS * 3:
        print(f"  ! {race_dir.name}: only {len(df)} usable frames, skipped")
        return None

    k = max(1, int(round(0.1 * FPS)))
    w = int(round(args.window * FPS))
    theta, moving = heading(df, k)

    df["race"] = race_dir.name
    df["track"] = meta.get("track", race_dir.name.split("__")[0])
    df["moving"] = moving
    df["turn_now"] = delta(theta, 0, w)
    for h in HORIZONS_S:
        df[f"turn_in_{h:g}s"] = delta(theta, int(round(h * FPS)), w)
    df["race_dir"] = str(race_dir)

    # drop frames close to a B press (bot reversing after a crash)
    df["recovering"] = False
    if "in_B" in df.columns and not args.keep_reversing:
        b = pd.to_numeric(df["in_B"], errors="coerce").fillna(0).to_numpy() > 0
        before = int(round(0.5 * FPS))
        after = int(round((args.horizon + args.window) * FPS))
        c = np.concatenate([[0], np.cumsum(b)])
        n = len(b)
        lo = np.clip(np.arange(n) - before, 0, n)
        hi = np.clip(np.arange(n) + after + 1, 0, n)
        df["recovering"] = (c[hi] - c[lo]) > 0
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--horizon", type=float, default=1.5, choices=HORIZONS_S,
                    help="seconds of warning before the turn")
    ap.add_argument("--window", type=float, default=0.5,
                    help="seconds over which the heading change is measured")
    ap.add_argument("--straight", type=float, default=8.0, help="max deg for STRAIGHT")
    ap.add_argument("--hard", type=float, default=35.0, help="min deg for a HARD turn")
    ap.add_argument("--sign", type=int, choices=[-1, 1], default=None,
                    help="force the left/right sign")
    ap.add_argument("--keep-reversing", action="store_true",
                    help="keep frames near B presses")
    args = ap.parse_args()

    races = sorted(p for p in args.processed.glob("*") if p.is_dir())
    frames = [d for d in (load_race(r, args) for r in races) if d is not None]
    if not frames:
        print(f"No extracted races found in {args.processed}. Run scripts/extract_all.ps1 first.")
        return
    df = pd.concat(frames, ignore_index=True)

    sign = args.sign
    if sign is None:
        col = stick_column(df)
        ok = df["turn_now"].notna() & df["moving"]
        if col and df.loc[ok, col].std() > 0:
            r = np.corrcoef(df.loc[ok, "turn_now"], df.loc[ok, col].astype(float))[0, 1]
            sign = 1 if r >= 0 else -1
            print(f"sign calibration: corr(turn_now, {col}) = {r:+.2f} -> sign {sign:+d}")
            if abs(r) < 0.2:
                print("  ! weak correlation; check the result and consider --sign")
        else:
            sign = 1
            print("  ! no stick input found; using sign +1 (verify, or pass --sign)")
    turn_cols = ["turn_now"] + [f"turn_in_{h:g}s" for h in HORIZONS_S]
    df[turn_cols] = df[turn_cols] * sign

    main_col = f"turn_in_{args.horizon:g}s"
    df["label"] = classify(df[main_col].to_numpy(float), args.straight, args.hard)

    has_img = df["image"].fillna("").astype(str).str.len() > 0
    keep = has_img & df["moving"] & (df["label"] != "") & ~df["recovering"]
    print(f"dropped {int((has_img & df['recovering']).sum())} images near reversing/crash recovery")
    out = df.loc[keep].copy()
    out["image"] = [str(Path(d) / im) for d, im in zip(out["race_dir"], out["image"])]

    cols = (["race", "track", "idx", "frame", "image", "label"] + turn_cols +
            ["p0_speed", "p0_rank", "p0_lap", "p0_char", "p0_effects", "p0_pathpt"])
    cols += [c for c in df.columns if c.startswith("in_")]
    args.out.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(args.out / "index.csv", index=False)
    (args.out / "config.json").write_text(json.dumps({
        "horizon_s": args.horizon, "window_s": args.window, "straight_deg": args.straight,
        "hard_deg": args.hard, "sign": sign, "classes": CLASSES, "fps": FPS}, indent=2))

    print(f"\n{len(out)} labelled images from {df['race'].nunique()} races "
          f"-> {args.out / 'index.csv'}")
    q = np.nanpercentile(np.abs(out[main_col]), [50, 75, 90, 99])
    print(f"|{main_col}| percentiles 50/75/90/99: " + " / ".join(f"{v:.1f}" for v in q) + " deg")
    tab = pd.crosstab(out["track"], out["label"]).reindex(columns=CLASSES, fill_value=0)
    print("\n" + tab.to_string())


if __name__ == "__main__":
    main()
