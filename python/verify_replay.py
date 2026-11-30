"""Compares a replayed race with the original (all columns except image).

py python/verify_replay.py <original race dir> <replayed race dir>
"""
import sys
from pathlib import Path

import pandas as pd


def main():
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    a = pd.read_csv(a_dir / "telemetry.csv", dtype=str, keep_default_na=False)
    b = pd.read_csv(b_dir / "telemetry.csv", dtype=str, keep_default_na=False)
    cols = [c for c in a.columns if c in b.columns and c != "image"]
    name = a_dir.name
    if len(a) != len(b):
        print(f"    MISMATCH {name}: {len(a)} rows original vs {len(b)} replayed")
        return 1
    diff = a[cols] != b[cols]
    bad_rows = int(diff.any(axis=1).sum())
    if bad_rows == 0:
        print(f"    IDENTICAL {name}: {len(a)} rows x {len(cols)} columns match exactly")
        return 0
    first = int(diff.any(axis=1).idxmax())
    bad_cols = [c for c in cols if diff[c].any()][:8]
    print(f"    MISMATCH {name}: {bad_rows}/{len(a)} rows differ, first at row {first}, columns {bad_cols}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
