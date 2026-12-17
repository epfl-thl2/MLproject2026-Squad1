"""Racing line from the CPU karts, and steering cues relative to it.

Angles follow the bot's convention: positive = right. Distances are game units,
times are frames (60 per second).
"""
import numpy as np
import pandas as pd

FPS = 60
STEP = 5.0          # spacing of the line points, in game units
CPUS = range(1, 8)  # p1..p7 are the computer karts
ROUTE_GAP = 200     # a lap this far from a line is on another road (Yoshi Valley forks)


def kart_speed(x, z):
    # positions only change every other row (game runs at 30 Hz), so diff over 2 rows
    v = np.full(len(x), np.nan)
    v[1:-1] = np.hypot(x[2:] - x[:-2], z[2:] - z[:-2]) / 2
    return v


def cpu_laps(df):
    """Every complete lap driven by a CPU kart in this race."""
    laps = []
    for i in CPUS:
        x = df[f"p{i}_x"].to_numpy(float)
        z = df[f"p{i}_z"].to_numpy(float)
        lap = df[f"p{i}_lap"].fillna(-1).to_numpy(int)
        kind = df[f"p{i}_type"].fillna(0).to_numpy(int)
        v = kart_speed(x, z)
        for k in np.unique(lap):
            # only the 3 race laps: CPUs keep lapping after the finish if our kart is still out there
            if k < 0 or k > 2 or k + 1 not in lap:
                continue
            rows = (lap == k) & ((kind & 0x8000) != 0) & ~np.isnan(x)
            if rows.sum() < FPS * 5:         # too short to be a real lap
                continue
            if np.nanmax(v[rows]) > 50:      # fell off and got respawned (normal speed is ~5)
                continue
            laps.append({"kart": i, "lap": int(k), "x": x[rows], "z": z[rows],
                         "speed": v[rows], "n_rows": int(rows.sum())})
    return laps


def pick_reference(laps):
    """The lap with the median length: a typical lap, not a crash or a shortcut."""
    n = sorted(l["n_rows"] for l in laps)[len(laps) // 2]
    return next(l for l in laps if l["n_rows"] == n)


def resample(x, z, step=STEP):
    """Points spaced `step` units apart along the path (instead of one per frame)."""
    d = np.hypot(np.diff(x), np.diff(z))
    keep = np.r_[True, d > 0]
    x, z = x[keep], z[keep]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]
    t = np.arange(0, s[-1], step)
    x, z = np.interp(t, s, x), np.interp(t, s, z)
    if np.hypot(x[-1] - x[0], z[-1] - z[0]) < step / 2:
        x, z = x[:-1], z[:-1]
    return x, z


def smooth_loop(a, win=9):
    """Moving average on a closed loop (the end wraps around to the start)."""
    h = win // 2
    return np.convolve(np.r_[a[-h:], a, a[:h]], np.ones(win) / win, "valid")


def wrap(a):
    """Angle in radians brought back to -pi..pi."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def project(line, x, z, max_jump=150):
    """Nearest line point for each position, searching near the previous match.

    Searching near the previous match stops a kart from jumping to another part of
    the track that happens to pass close by. Also returns the sideways distance
    to the line (lat, positive = right of the line)."""
    lx, lz, n = line["x"], line["z"], line["n"]
    idx = np.zeros(len(x), int)
    prev = -1
    for t in range(len(x)):
        if np.isnan(x[t]):
            idx[t] = max(prev, 0)
            continue
        # a big jump between two rows means a respawn: search the whole line again
        jumped = t > 0 and np.hypot(x[t] - x[t - 1], z[t] - z[t - 1]) > 100
        if prev >= 0 and not jumped:
            w = (prev + np.arange(-20, 81)) % n
            d = np.hypot(lx[w] - x[t], lz[w] - z[t])
            j = d.argmin()
            if d[j] < max_jump:
                prev = idx[t] = w[j]
                continue
        prev = idx[t] = np.hypot(lx - x[t], lz - z[t]).argmin()

    tx, tz = np.cos(line["heading"][idx]), np.sin(line["heading"][idx])
    lat = tx * (z - lz[idx]) - tz * (x - lx[idx])
    return idx, lat


def lap_line(lap):
    """Turn one lap into a smooth line with a heading at each point."""
    x, z = resample(lap["x"], lap["z"])
    x, z = smooth_loop(x), smooth_loop(z)
    heading = np.arctan2(np.roll(z, -1) - z, np.roll(x, -1) - x)
    return {"x": x, "z": z, "n": len(x), "heading": heading}


def strays(line, x, z):
    """Share of a lap's points that are far from the line."""
    i, _ = project(line, x, z)
    return np.mean(np.hypot(x - line["x"][i], z - line["z"][i]) > ROUTE_GAP)


def split_routes(laps):
    # on tracks that fork (Yoshi Valley), laps that go another way start their own route.
    # A lap joins a route if under 5% of its points are far from it; routes seen only once are dropped.
    n = pick_reference(laps)["n_rows"]
    groups = []
    for l in sorted(laps, key=lambda l: abs(l["n_rows"] - n)):
        g = next((g for g in groups if strays(g["line"], l["x"], l["z"]) < 0.05), None)
        if g:
            g["laps"].append(l)
        else:
            groups.append({"line": lap_line(l), "laps": [l]})
    return [g["laps"] for g in groups if len(g["laps"]) > 1] or [groups[0]["laps"]]


def build_line(df):
    """Racing line(s) of one race, from its telemetry. None if no CPU finished a lap."""
    laps = cpu_laps(df)
    if not laps:
        return None
    routes = [build_route(g) for g in split_routes(laps)]
    # how far CPUs normally drift from the line: wider than this counts as off the line
    p95 = float(np.percentile(np.concatenate([r.pop("lats") for r in routes]), 95))
    for r in routes:
        r["lat_p95"] = p95
    line = routes[0]
    line["routes"] = routes
    return line


def build_route(laps):
    """One route: the line of the first lap, plus CPU speed and timing along it."""
    line = lap_line(laps[0])
    n, heading = line["n"], line["heading"]

    # CPU speed and spread around the line, from every complete CPU lap
    buckets = [[] for _ in range(n)]
    lats = []
    for l in laps:
        i, lat = project(line, l["x"], l["z"])
        if l is not laps[0]:
            lats.append(np.abs(lat))
        for j, v in zip(i, l["speed"]):
            if np.isfinite(v) and v > 0.5:
                buckets[j].append(v)
    speed = np.array([np.median(b) if b else np.nan for b in buckets])
    ok = ~np.isnan(speed)
    speed = np.interp(np.arange(n), np.flatnonzero(ok), speed[ok], period=n)
    speed = smooth_loop(speed, 15)

    # time a CPU needs from the start of the line to each point
    dt = STEP / speed
    line["speed"] = speed
    line["t"] = np.r_[0, np.cumsum(dt)[:-1]]
    line["lap_time"] = dt.sum()
    line["turn"] = np.r_[0, np.cumsum(wrap(np.diff(heading)))]
    line["lats"] = np.concatenate(lats or [np.zeros(1)])
    line["length"] = n * STEP
    return line


def ahead(line, idx, frames):
    """Index of the line point reached `frames` after idx, not wrapped (0..2n-1)."""
    t2 = np.r_[line["t"], line["t"] + line["lap_time"]]
    return np.minimum(np.searchsorted(t2, line["t"][idx] + frames), 2 * line["n"] - 1)


def target_point(line, tgt, lat):
    # keep the player's lane while it is inside the normal CPU spread,
    # otherwise aim for the edge of that spread
    off = np.clip(lat, -line["lat_p95"], line["lat_p95"])
    h = line["heading"][tgt]
    return line["x"][tgt] - np.sin(h) * off, line["z"][tgt] + np.cos(h) * off


def cue_angle(x, z, yaw, tx, tz):
    """Angle in degrees between where the kart faces and the target (+ = turn right)."""
    yr = yaw * np.pi / 32768  # the game stores a full turn as 65536
    hx, hz = -np.sin(yr), np.cos(yr)
    dx, dz = tx - x, tz - z
    return np.degrees(np.arctan2(hx * dz - hz * dx, hx * dx + hz * dz))


def line_turn(line, idx, start_s, len_s):
    """How much the line bends between start_s and start_s + len_s seconds ahead."""
    n, turn, h = line["n"], line["turn"], line["heading"]
    full = turn[-1] + wrap(h[0] - h[-1])          # total rotation over one lap
    turn2 = np.r_[turn, turn + full, turn + 2 * full]
    a = ahead(line, idx, start_s * FPS)
    b = ahead(line, a % n, len_s * FPS) + (a // n) * n
    return np.degrees(turn2[b] - turn2[a])


def label_route(line, x, z, yaw, horizon, window):
    """Cue for every frame: aim at where a CPU would be `horizon` seconds later."""
    idx, lat = project(line, x, z)
    tgt = ahead(line, idx, horizon * FPS) % line["n"]
    tx, tz = target_point(line, tgt, lat)
    yr = yaw * np.pi / 32768
    facing = np.arctan2(np.cos(yr), -np.sin(yr))
    return {
        "line_idx": idx,
        "line_lat": lat,
        "line_heading_err": np.degrees(wrap(facing - line["heading"][idx])),
        "cue_angle": cue_angle(x, z, yaw, tx, tz),
        f"line_turn_in_{horizon:g}s": line_turn(line, idx, horizon, window),
        "line_tx": tx,
        "line_tz": tz,
    }


def label_race(df, line, horizon=1.5, window=0.5):
    """Labels for our kart (p0) in one race, one row per telemetry row."""
    x = df["p0_x"].to_numpy(float)
    z = df["p0_z"].to_numpy(float)
    yaw = df["p0_yaw"].to_numpy(float)
    routes = line["routes"]
    labs = [label_route(r, x, z, yaw, horizon, window) for r in routes]
    n = len(x)
    t = np.arange(n)
    pick = np.zeros(n, int)
    if len(routes) > 1:
        # take the route the kart stays closest to over the next horizon + window seconds
        d = [np.hypot(x - r["x"][l["line_idx"]], z - r["z"][l["line_idx"]]) for r, l in zip(routes, labs)]
        c = np.c_[np.zeros(len(routes)), np.nan_to_num(d).cumsum(1)]
        end = np.minimum(t + int((horizon + window) * FPS), n - 1) + 1
        pick = ((c[:, end] - c[:, t]) / (end - t)).argmin(0)
    out = {k: np.array([l[k] for l in labs])[pick, t] for k in labs[0]}
    out["line_route"] = pick
    return pd.DataFrame(out, index=df.index)
