"""Per-frame quality flag for player 1: clean, or what went wrong."""
import numpy as np
import pandas as pd

FPS = 60
CRASH = 0x0D000000  # status bits that are only set while the kart is knocked over or stopped by a hit
# when several flags apply, the first one in this list wins
ORDER = ["respawn", "crash", "stuck", "reversing", "spin", "wall_hit", "stopped", "off_road", "off_line"]
# frames that are always left out of the dataset: no sensible steering cue exists there
DROP = ["crash", "stuck"]


def dilate(mask, before, after):
    # frame t is flagged if the mask is set anywhere in [t - before, t + after]
    c = np.r_[0, np.cumsum(mask)]
    n = len(mask)
    lo = np.clip(np.arange(n) - before, 0, n)
    hi = np.clip(np.arange(n) + after + 1, 0, n)
    return (c[hi] - c[lo]) > 0


def road_surfaces(df):
    """Surface types the CPU karts drive on more than 2% of the time: that is the road."""
    cols = [f"p{i}_surface" for i in range(1, 8) if f"p{i}_surface" in df]
    if not cols:
        return None
    share = pd.concat([df[c] for c in cols]).value_counts(normalize=True)
    return set(share[share > 0.02].index)


def diff2(a):
    """Change over 2 rows (positions only update every other row)."""
    d = np.zeros(len(a))
    d[1:-1] = a[2:] - a[:-2]
    return d


def net_move(x, z, half):
    # straight-line distance between the positions `half` rows before and after each frame
    i = np.arange(len(x))
    a, b = np.clip(i - half, 0, len(x) - 1), np.clip(i + half, 0, len(x) - 1)
    return np.hypot(x[b] - x[a], z[b] - z[a])


def window_mean(a, half):
    """Mean of `a` over `half` rows on each side of every frame."""
    c = np.r_[0, np.cumsum(np.nan_to_num(a))]
    i = np.arange(len(a))
    lo, hi = np.clip(i - half, 0, len(a)), np.clip(i + half + 1, 0, len(a))
    return (c[hi] - c[lo]) / (hi - lo)


def stuck(x, z, speed, half=5 * FPS):
    # barely moved over +-5 s and slow on average. The speed test keeps tight
    # hairpins out, where the kart ends up close to where it was but drove fast.
    return (net_move(x, z, half) < 300) & (window_mean(speed, half) < 1.5)


def quality_flags(df, line_lat, lat_p95, roads):
    """One word per frame: "clean" or the main thing that went wrong."""
    x = df["p0_x"].to_numpy(float)
    z = df["p0_z"].to_numpy(float)
    yaw = df["p0_yaw"].to_numpy(float)
    speed = df["p0_speed"].to_numpy(float)
    b = np.zeros(len(df), bool)
    if "in_B" in df:
        b = pd.to_numeric(df["in_B"], errors="coerce").fillna(0).to_numpy() > 0
    effects = df["p0_effects"].fillna(0).astype("int64").to_numpy()
    pad = int(0.3 * FPS)  # also flag 0.3 s before and after each event

    # yaw is 0..65535 for a full turn; this takes the short way round
    yaw_rate = np.abs((diff2(yaw) + 32768) % 65536 - 32768)
    fast_turn = yaw_rate > 1500
    # single spikes happen on bumps; a spin keeps turning for a while
    spin = np.convolve(fast_turn, np.ones(21), "same") >= 8

    # wall hit: speed halves within 0.2 s without braking (B)
    prev = np.r_[np.full(12, np.nan), speed[:-12]]
    wall = (speed < 0.5 * prev) & (prev > 1) & ~b

    flags = {
        "respawn": dilate(np.hypot(diff2(x), diff2(z)) > 100, pad, pad),
        "crash": dilate((effects & CRASH) != 0, pad, pad),
        "stuck": stuck(x, z, speed),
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
