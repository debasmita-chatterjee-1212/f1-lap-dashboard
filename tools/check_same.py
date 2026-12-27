"""Check that two CSV files from track_map.py hold the same results.

    python check_same.py track_map_sections_before.csv track_map_sections.csv
    python check_same.py track_map_corners_before.csv track_map_corners.csv
"""
import sys

import numpy as np
import pandas as pd


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
    if list(a.columns) != list(b.columns):
        raise SystemExit(f"DIFFERENT columns:\n  {list(a.columns)}\n  {list(b.columns)}")
    if len(a) != len(b):
        raise SystemExit(f"DIFFERENT number of rows: {len(a)} vs {len(b)}")
    bad = 0
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            same = np.isclose(x, y, rtol=0, atol=1e-9, equal_nan=True)
        else:
            same = (x.fillna("") == y.fillna(""))
        if not same.all():
            bad += 1
            i = int(np.flatnonzero(~np.asarray(same))[0])
            print(f"DIFFERENT in column '{col}', first at row {i + 2}: {x.iloc[i]} vs {y.iloc[i]}")
    if bad:
        raise SystemExit(f"{bad} column(s) differ.")
    print(f"SAME: {len(a)} rows x {len(a.columns)} columns match.")


if __name__ == "__main__":
    main()
