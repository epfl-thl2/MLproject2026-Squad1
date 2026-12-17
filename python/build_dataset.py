"""Builds data/dataset/index.csv from the races in data/processed.

Labels (HARD_LEFT / LEFT / STRAIGHT / RIGHT / HARD_RIGHT), positive angle = right:
  line        steering needed to reach the CPU racing line `horizon` seconds ahead,
              from the kart's current position and facing (default)
  bend        how much the racing line itself bends `horizon` seconds ahead
  trajectory  heading change of player 1 `horizon` seconds later (old labels)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import racing_line as rl
from quality import DROP, quality_flags, road_surfaces

ROOT = Path(__file__).resolve().parents[1]
FPS = 60
CLASSES = ["HARD_LEFT", "LEFT", "STRAIGHT", "RIGHT", "HARD_RIGHT"]
HORIZONS_S = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def heading(df, k):
    """Direction our kart is actually moving (from its positions k rows apart), and when it moves."""
    x = df["p0_x"].to_numpy(float)
    z = df["p0_z"].to_numpy(float)
    n = len(x)
    dx = np.full(n, np.nan)
    dz = np.full(n, np.nan)
    dx[k:n - k] = x[2 * k:] - x[:n - 2 * k]
    dz[k:n - k] = z[2 * k:] - z[:n - 2 * k]
    dist = np.hypot(dx, dz)
    ref = np.nanmedian(dist[dist > 0]) if np.any(dist > 0) else 1.0
    moving = np.nan_to_num(dist) > 0.15 * ref  # standing still gives a meaningless direction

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
    """Angle in degrees -> one of the 5 cues (empty where the angle is unknown)."""
    lab = np.full(deg.shape, "", dtype=object)
    lab[deg <= -hard] = "HARD_LEFT"
    lab[(deg > -hard) & (deg <= -straight)] = "LEFT"
    lab[np.abs(deg) < straight] = "STRAIGHT"
    lab[(deg >= straight) & (deg < hard)] = "RIGHT"
    lab[deg >= hard] = "HARD_RIGHT"
    lab[np.isnan(deg)] = ""
    return lab


def stick_column(df):
    """Name of the left/right stick column (bot and human recordings name it differently)."""
    cols = [c for c in df.columns if c.startswith("in_") and "X_Axis" in c]
    return cols[0] if cols else None


def is_cpu_col(c):
    """True for the columns of CPU karts p1..p7."""
    return c[:1] == "p" and c[1:2] in "1234567" and c[2:3] == "_"


def load_race(race_dir, args):
    """Read one race folder and add the labels and quality flag to every row."""
    csv = race_dir / "telemetry.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv, low_memory=False)
    meta = json.loads((race_dir / "meta.json").read_text(encoding="utf-8-sig")) \
        if (race_dir / "meta.json").exists() else {}
    df = df.dropna(subset=["p0_x", "p0_z"]).reset_index(drop=True).copy()
    if len(df) < FPS * 3:
        print(f"  ! {race_dir.name}: only {len(df)} usable frames, skipped")
        return None

    if args.labels != "trajectory":
        line = rl.build_line(df)
        if line is None:
            print(f"  ! {race_dir.name}: no complete CPU lap, skipped")
            return None
        df = df.join(rl.label_race(df, line, args.horizon, args.window))
        df["quality"] = quality_flags(df, df["line_lat"].to_numpy(), line["lat_p95"], road_surfaces(df))
    # only player 1 is needed from here on
    df = df[[c for c in df.columns if not is_cpu_col(c)]].copy()

    k = max(1, int(round(0.1 * FPS)))
    w = int(round(args.window * FPS))
    theta, moving = heading(df, k)

    df["race"] = race_dir.name
    df["track"] = meta.get("track", race_dir.name.split("__")[0])
    df["driver"] = meta.get("driver", "human" if "movie" in meta else "bot")
    df["moving"] = moving
    df["turn_now"] = delta(theta, 0, w)
    for h in HORIZONS_S:
        df[f"turn_in_{h:g}s"] = delta(theta, int(round(h * FPS)), w)
    df["race_dir"] = str(race_dir)

    # trajectory labels: drop frames close to a B press (bot reversing after a crash)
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--labels", choices=["line", "bend", "trajectory"], default="line")
    ap.add_argument("--horizon", type=float, default=2.5, choices=HORIZONS_S,
                    help="seconds ahead on the racing line (2.5 warns ~1.5 s before a turn, 1.5 only ~0.7 s)")
    ap.add_argument("--window", type=float, default=0.5,
                    help="seconds over which the heading change is measured")
    ap.add_argument("--straight", type=float, default=8.0, help="max deg for STRAIGHT")
    ap.add_argument("--hard", type=float, default=35.0, help="min deg for a HARD turn")
    ap.add_argument("--sign", type=int, choices=[-1, 1], default=None,
                    help="force the left/right sign of the trajectory angles")
    ap.add_argument("--clean-only", action="store_true",
                    help="line labels: keep only frames with quality == clean")
    ap.add_argument("--keep-reversing", action="store_true",
                    help="trajectory labels: keep frames near B presses")
    args = ap.parse_args()
    line_mode = args.labels != "trajectory"

    races = sorted(p for p in args.processed.glob("*") if p.is_dir())
    frames = [d for d in (load_race(r, args) for r in races) if d is not None]
    if not frames:
        print(f"No extracted races found in {args.processed}. Run scripts/extract_all.ps1 first.")
        return
    df = pd.concat(frames, ignore_index=True)

    # check which way is "right" for the trajectory angles: they should go
    # the same way as the stick when the bot steers
    sign = args.sign
    if sign is None:
        col = stick_column(df)
        ok = df["turn_now"].notna() & df["moving"] & (df["driver"] != "ai")
        if "quality" in df:
            ok &= df["quality"] == "clean"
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

    traj_col = f"turn_in_{args.horizon:g}s"
    bend_col = f"line_turn_in_{args.horizon:g}s"
    main_col = {"line": "cue_angle", "bend": bend_col, "trajectory": traj_col}[args.labels]
    df["label"] = classify(df[main_col].to_numpy(float), args.straight, args.hard)

    # only rows with a screenshot go into the dataset (one every 4th frame)
    has_img = df["image"].fillna("").astype(str).str.len() > 0
    keep = has_img & (df["label"] != "")
    if line_mode:
        for q in DROP:
            print(f"dropped {int((keep & (df['quality'] == q)).sum())} {q} images")
        keep &= ~df["quality"].isin(DROP)
        if args.clean_only:
            keep &= df["quality"] == "clean"
        print(f"kept {int((keep & (df['quality'] != 'clean')).sum())} images with a quality flag")
    else:
        keep &= df["moving"] & ~df["recovering"]
        print(f"dropped {int((has_img & df['recovering']).sum())} images near reversing/crash recovery")
    out = df.loc[keep].copy()
    out["image"] = [str(Path(d) / im) for d, im in zip(out["race_dir"], out["image"])]
    missing = ~out["image"].map(lambda p: Path(p).exists())
    if missing.any():
        print(f"  ! {int(missing.sum())} images missing on disk, dropped "
              f"(races: {', '.join(out.loc[missing, 'race'].unique())})")
        out = out[~missing]

    line_cols = ["cue_angle", bend_col, "line_lat", "line_heading_err", "line_route", "quality"]
    cols = ["race", "track", "driver", "idx", "frame", "image", "label"]
    cols += (line_cols if line_mode else []) + turn_cols
    cols += [c for c in ["p0_speed", "p0_rank", "p0_lap", "p0_char", "p0_effects", "p0_pathpt", "p0_surface"]
             if c in df.columns]
    cols += [c for c in df.columns if c.startswith("in_")]
    args.out.mkdir(parents=True, exist_ok=True)
    # only the image goes into the model; the other columns are for splitting and analysis
    out[cols].to_csv(args.out / "index.csv", index=False)
    (args.out / "config.json").write_text(json.dumps({
        "labels": args.labels, "horizon_s": args.horizon, "window_s": args.window,
        "straight_deg": args.straight, "hard_deg": args.hard, "sign": sign,
        "clean_only": args.clean_only, "classes": CLASSES, "fps": FPS}, indent=2))

    print(f"\n{len(out)} labelled images from {df['race'].nunique()} races "
          f"-> {args.out / 'index.csv'}")
    q = np.nanpercentile(np.abs(out[main_col]), [50, 75, 90, 99])
    print(f"|{main_col}| percentiles 50/75/90/99: " + " / ".join(f"{v:.1f}" for v in q) + " deg")
    if line_mode:
        col = stick_column(out)
        steered = out[out["driver"] != "ai"]
        if col and len(steered):
            r = np.corrcoef(steered["cue_angle"], steered[col].astype(float))[0, 1]
            print(f"corr(cue_angle, {col}) = {r:+.2f}")
        clean = (out["quality"] == "clean") & out[traj_col].notna()
        traj = classify(out.loc[clean, traj_col].to_numpy(float), args.straight, args.hard)
        print(f"agreement with trajectory labels on clean frames: {(traj == out.loc[clean, 'label']).mean():.1%}")
    tab = pd.crosstab(out["track"], out["label"]).reindex(columns=CLASSES, fill_value=0)
    print("\n" + tab.to_string())
    if line_mode:
        print("\n" + pd.crosstab(out["track"], out["quality"]).to_string())
    print("\n" + out.groupby("driver").agg(races=("race", "nunique"), images=("image", "size")).to_string())


if __name__ == "__main__":
    main()
