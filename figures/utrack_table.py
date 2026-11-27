"""Table 4: this dataset and UTrack, 2008-2017 (13 countries, all tagged land, La Plata basin).

What it makes
  The body rows of Table 4 of the paper, in LaTeX, with the columns
    TES: UTrack all land (1), UTrack land in our domain (2), this dataset (3), domain effect (1)-(2),
         remainder (2)-(3); CIES: UTrack, this dataset; from beyond the domain: UTrack, this dataset;
    P ratio: precipitation implied by UTrack and ERA5 evaporation over ERA5 precipitation.
  Differences are taken before rounding. It also prints the numbers quoted with the table in Sect. 3.4.

Inputs
  --utrack-derived   comparison.npz (utrack_compare.py)
  --source-regions   the yearly source regions of every receptor: by default
                     derived/sources_by_region_yearly.nc, written by derive.py of this folder; the file of
                     the paper's own analysis, source_regions_1990_2019.npz, works too (utrack_common.py)

Output
  figures/output/table4_utrack.tex (or --out), also printed

Usage
  python utrack_table.py

Cost
  Seconds.
"""
import argparse
from pathlib import Path

import numpy as np

from utrack_common import DEFAULT as SOURCE_REGIONS, load_source_regions

HERE = Path(__file__).resolve().parent


def sgn(x):
    s = f"{x:.1f}"
    if s in ("0.0", "-0.0"):
        return "$0.0$"
    return f"$+{s}$" if x > 0 else f"$-{s[1:]}$"


def main(C, S, out):
    keys = list(C["keys"])
    fl = C["ut_flows"]
    Wlp, Wtag, Pe = C["Wlp"], C["Wtag"], C["era5_p_window"]
    rows = []
    for name, r in zip(C["countries"], C["rows"]):
        g = dict(zip(keys, r))
        rows.append((str(name), g["ut_tes_all"], g["ut_tes_dom"], g["ours"], g["dom"], g["rem"], g["ut_cies"], g["ours_cies"],
                     g["ut_out"], g["ours_out"], g["p_ratio"]))

    sel = (S["years"] >= 2008) & (S["years"] <= 2017)
    w = np.cos(np.deg2rad(S["tag_lat"]))
    reg = S["regions"][sel].sum(axis=0)
    den = (S["tagged_precip"][sel] * w).sum(axis=0)
    land, ocean = reg[:, :14].sum(axis=1), reg[:, 14]

    def group(label, wt, m):
        p = (wt * fl[0]).sum()
        a, b = 100 * (wt * (fl[1] + fl[3])).sum() / p, 100 * (wt * fl[1]).sum() / p
        o = 100 * land[m].sum() / den[m].sum()
        out_u = 100 * (wt * (fl[3] + fl[4])).sum() / p
        out_o = 100 - 100 * (land[m].sum() + ocean[m].sum()) / den[m].sum()
        return (label, a, b, o, a - b, b - o, None, None, out_u, out_o, p / (wt * Pe).sum())

    rows2 = [group("All tagged land", Wtag, np.ones_like(den, bool)), group("La Plata basin", Wlp, S["laplata_receptors"])]
    lines = []
    for rs in (rows, rows2):
        for x in rs:
            n, a, b, o, d, m, cu, co, ou, oo, pr = x
            cc = f"{cu:.1f} & {co:.1f}" if cu is not None else "-- & --"
            lines.append(rf"\textbf{{{n}}} & {a:.1f} & {b:.1f} & {o:.1f} & {d:.1f} & {sgn(m)} & {cc} & {ou:.1f} & {oo:.1f} & {pr:.2f} \\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten {out}\n")

    # Numbers quoted with the table (Sect. 3.4)
    g = [dict(zip(keys, r)) for r in C["rows"]]
    names = [str(n) for n in C["countries"]]
    rem = np.array([x["rem"] for x in g])
    big = rem > 1.5
    print(f"r(TES in domain) = {np.corrcoef([x['ut_tes_dom'] for x in g], [x['ours'] for x in g])[0, 1]:.3f}, "
          f"r(CIES) = {np.corrcoef([x['ut_cies'] for x in g], [x['ours_cies'] for x in g])[0, 1]:.3f}")
    print(f"remainder: {rem[big].min():.1f} to {rem[big].max():.1f} points in {big.sum()} countries; "
          f"within {np.abs(rem[~big]).max():.1f} points in {', '.join(n for n, b in zip(names, big) if not b)}")
    print("remainder sorted:", sorted((round(float(r), 1), n) for r, n in zip(rem, names)))
    print("CIES differences:", sorted((round(float(x["ut_cies"] - x["ours_cies"]), 1), n) for x, n in zip(g, names)))
    pr = [x["p_ratio"] for x in g]
    print(f"P ratio, countries: {min(pr):.2f} to {max(pr):.2f}")
    d_pe = np.array([x["ut_tes_dom_pe"] - x["ut_tes_dom"] for x in g])
    print(f"UTrack TES in domain over ERA5 P instead: changes by up to {np.abs(d_pe).max():.1f} points; difference from this "
          f"dataset {min(x['ut_tes_dom_pe'] - x['ours'] for x, b in zip(g, big) if b):.1f} to "
          f"{max(x['ut_tes_dom_pe'] - x['ours'] for x, b in zip(g, big) if b):.1f} points in the same {big.sum()} countries")
    ne = [n for n in names if n in ("French Guiana", "Guyana", "Suriname", "Venezuela")]
    de = [x["dom"] for x, n in zip(g, names) if n in ne]
    print(f"domain effect in UTrack on the north-eastern coast ({', '.join(ne)}): {min(de):.1f} to {max(de):.1f} points")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--utrack-derived", type=Path, default=HERE / "derived" / "utrack")
    p.add_argument("--source-regions", type=Path, default=SOURCE_REGIONS)
    p.add_argument("--out", type=Path, default=HERE / "output" / "table4_utrack.tex")
    a = p.parse_args()
    main(np.load(a.utrack_derived / "comparison.npz"), load_source_regions(a.source_regions), a.out)
