"""Per-frame quality flag for player 1: clean, or what went wrong."""
import numpy as np
import pandas as pd

FPS = 60
CRASH = 0x0D000000
ORDER = ["respawn", "crash", "reversing", "spin", "wall_hit", "stopped", "off_road", "off_line"]
# flags whose frames build_dataset.py leaves out of the dataset
DROP = ["crash"]


def dilate(mask, before, after):
    # frame t is flagged if the mask is set anywhere in [t - before, t + after]
    c = np.r_[0, np.cumsum(mask)]
    n = len(mask)
    lo = np.clip(np.arange(n) - before, 0, n)
    hi = np.clip(np.arange(n) + after + 1, 0, n)
    return (c[hi] - c[lo]) > 0


def road_surfaces(df):
    cols = [f"p{i}_surface" for i in range(1, 8) if f"p{i}_surface" in df]
    if not cols:
        return None
    share = pd.concat([df[c] for c in cols]).value_counts(normalize=True)
    return set(share[share > 0.02].index)


def diff2(a):
    d = np.zeros(len(a))
    d[1:-1] = a[2:] - a[:-2]
    return d


def quality_flags(df, line_lat, lat_p95, roads):
    x = df["p0_x"].to_numpy(float)
    z = df["p0_z"].to_numpy(float)
    yaw = df["p0_yaw"].to_numpy(float)
    speed = df["p0_speed"].to_numpy(float)
    b = np.zeros(len(df), bool)
    if "in_B" in df:
        b = pd.to_numeric(df["in_B"], errors="coerce").fillna(0).to_numpy() > 0
    effects = df["p0_effects"].fillna(0).astype("int64").to_numpy()
    pad = int(0.3 * FPS)

    yaw_rate = np.abs((diff2(yaw) + 32768) % 65536 - 32768)
    fast_turn = yaw_rate > 1500
    # single spikes happen on bumps; a spin keeps turning for a while
    spin = np.convolve(fast_turn, np.ones(21), "same") >= 8

    prev = np.r_[np.full(12, np.nan), speed[:-12]]
    wall = (speed < 0.5 * prev) & (prev > 1) & ~b

    flags = {
        "respawn": dilate(np.hypot(diff2(x), diff2(z)) > 100, pad, pad),
        "crash": dilate((effects & CRASH) != 0, pad, pad),
        "reversing": dilate(b, pad, pad),
        "spin": dilate(spin, pad, pad),
        "wall_hit": dilate(wall, pad, pad),
        "stopped": speed < 0.3 * np.nanmedian(speed),
        "off_road": (~df["p0_surface"].isin(roads).to_numpy()
                     if roads is not None and "p0_surface" in df else np.zeros(len(df), bool)),
        "off_line": np.abs(line_lat) > 1.5 * lat_p95,
    }
    out = np.full(len(df), "clean", dtype=object)
    for name in reversed(ORDER):
        out[flags[name]] = name
    return pd.Series(out, index=df.index, name="quality")
