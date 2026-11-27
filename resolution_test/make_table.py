"""Step 6: the rows of Table A1 of the paper, as LaTeX.

Reads {work}/results/2001-2018/metrics.csv, written by compare.py, and prints one row per region:
TES of the published dataset, its change at each coarse grid, the remainder of Table 3a, and the
changes of CIES and of the tracked fraction f at 1.5 deg, in percentage points. Differences are
computed before rounding. Grids without results print a dash.

    python make_table.py
"""
import argparse
from pathlib import Path

import pandas as pd

from common import COUNTRIES, WORK, slug
from compare import REMAINDER3A

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--work", type=Path, default=WORK)
args = parser.parse_args()
t = pd.read_csv(args.work / "results" / "2001-2018" / "metrics.csv")
t["grid"] = t["grid"].astype(float)


def value(region, grid, quantity):
    row = t[(t.region == region) & (t.grid == grid)]
    return None if row.empty or pd.isna(row[quantity].iloc[0]) else float(row[quantity].iloc[0])


def signed(x):
    if x is None:
        return "--"
    s = f"{x:.1f}"
    return "$0.0$" if s in ("0.0", "-0.0") else f"${'+' if x > 0 else '-'}{abs(x):.1f}$"


names = [(slug(c), c) for c in COUNTRIES] + [("la_plata", "La Plata basin"), ("all_receptors", "All receptors")]
for region, label in names:
    base = value(region, 0.25, "TES")
    cells = [f"{base:.1f}"]
    for grid in (0.5, 1.0, 1.5):
        v = value(region, grid, "TES")
        cells.append(signed(None if v is None else v - base))
    cells.append(signed(REMAINDER3A[region]) if region in REMAINDER3A else "")
    c0, c1 = value(region, 0.25, "CIES"), value(region, 1.5, "CIES")
    cells.append(signed(c1 - c0) if c0 is not None and c1 is not None else "")
    f0, f1 = value(region, 0.25, "f"), value(region, 1.5, "f")
    cells.append(signed(f1 - f0) if f1 is not None else "--")
    sep = r" \midrule" if region == "venezuela" else ""
    print(rf"\textbf{{{label}}} & " + " & ".join(cells) + r" \\" + sep)
