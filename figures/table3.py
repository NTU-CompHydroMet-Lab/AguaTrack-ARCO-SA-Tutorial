"""Table 3: TES and CIES of 13 South American countries, 2001-2018, against WAM2layers v2 and 3D-QIBT.

What it makes: prints Table 3a (TES: WAM2layers v2 with all land and with land inside our domain, this
dataset, the domain effect, the remainder, 3D-QIBT) and Table 3b (CIES), and writes
figures/output/table3.csv. TES is the share of precipitation that evaporated from land (for this
dataset, land inside the domain); CIES the share that evaporated from the same country. All shares are
area-weighted sums over the receptors of a country, in % of their precipitation.

Inputs: derived/sources_by_region_yearly.nc (derive.py) and derived/link_v2.npz (derive_link.py).
The 3D-QIBT values of Dirmeyer et al. (2009) and the WAM2layers v2 CIES are typed in below as Link et
al. (2020) report them. The script also prints the v2 CIES recomputed from the matrices of Link et al.
(2020) as a check; it agrees to 0.05 points, and Chile (1.45) rounds to 1.5 instead of the published 1.4.

Usage: python table3.py [--derived DIR] [--out DIR]
Cost: a few seconds.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PERIOD = range(2001, 2019)      # the period of the WAM2layers v2 dataset
# As reported by Link et al. (2020): WAM2layers v2 TES and CIES, 3D-QIBT TES and CIES (%).
PUBLISHED = {
    "Argentina": (50.6, 19.0, 59.5, 27.9), "Bolivia": (59.4, 16.0, 82.7, 24.2),
    "Brazil": (36.7, 28.9, 56.7, 46.3), "Chile": (4.3, 1.4, 8.1, 5.4),
    "Colombia": (37.1, 11.6, 49.9, 10.9), "Ecuador": (38.5, 7.6, 62.7, 4.9),
    "French Guiana": (12.0, 2.3, 14.5, 2.6), "Guyana": (16.4, 3.2, 19.1, 3.2),
    "Paraguay": (61.9, 6.5, 90.0, 13.0), "Peru": (49.2, 16.5, 71.8, 25.9),
    "Suriname": (14.8, 3.0, 18.2, 2.8), "Uruguay": (55.3, 2.8, 75.1, 8.1),
    "Venezuela": (27.0, 9.8, 29.4, 9.1),
}


def period_sums(ds, years):
    """Region sums (receptor, 15) and area-weighted precipitation (receptor) over the given years."""
    sel = ds.sel(year=list(years))
    reg = sel.e_track_by_region.values.sum(axis=0)
    den = (sel.tagged_precip.values * np.cos(np.deg2rad(sel.tag_lat.values))).sum(axis=0)
    return reg, den


def compute(derived=C.DERIVED):
    """One dict per country with the values of Table 3, unrounded."""
    ds = C.load_derived(Path(derived) / "sources_by_region_yearly.nc")
    L = np.load(Path(derived) / "link_v2.npz")
    reg, den = period_sums(ds, PERIOD)
    land_in = reg[:, :C.OCEAN].sum(axis=1)          # the 13 countries and other land inside the domain
    rc = ds.receptor_country.values
    rows = []
    for k, n in enumerate(C.COUNTRIES):
        m = rc == k + 1
        d = den[m].sum()
        r = dict(country=n, receptors=int(m.sum()),
                 tes_v2=L["tes_all"][k], tes_v2_dom=L["tes_dom"][k], tes_ours=100 * land_in[m].sum() / d,
                 tes_qibt=PUBLISHED[n][2],
                 cies_v2=PUBLISHED[n][1], cies_ours=100 * reg[m, k].sum() / d, cies_qibt=PUBLISHED[n][3],
                 tes_v2_published=PUBLISHED[n][0], cies_v2_matrices=L["cies"][k])
        r["domain_effect"] = r["tes_v2"] - r["tes_v2_dom"]
        r["remainder"] = r["tes_v2_dom"] - r["tes_ours"]
        rows.append(r)
    return rows


def signed(v):
    s = f"{v:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", type=Path, default=C.DERIVED)
    ap.add_argument("--out", type=Path, default=C.OUTPUT)
    args = ap.parse_args()
    rows = compute(args.derived)

    print("Table 3a. TES, 2001-2018 (% of precipitation)")
    print(f"{'Country':<14}{'v2 all land':>12}{'v2 in domain':>13}{'this dataset':>13}{'domain eff.':>12}"
          f"{'remainder':>10}{'3D-QIBT':>9}")
    print(f"{'':<14}{'(1)':>12}{'(2)':>13}{'(3)':>13}{'(1)-(2)':>12}{'(2)-(3)':>10}")
    for r in rows:
        print(f"{r['country']:<14}{r['tes_v2']:12.1f}{r['tes_v2_dom']:13.1f}{r['tes_ours']:13.1f}"
              f"{r['domain_effect']:12.1f}{signed(r['remainder']):>10}{r['tes_qibt']:9.1f}")
    print("\nTable 3b. CIES, 2001-2018 (% of precipitation)")
    print(f"{'Country':<14}{'WAM2layers v2':>14}{'this dataset':>13}{'3D-QIBT':>9}   check: v2 from the matrices")
    for r in rows:
        print(f"{r['country']:<14}{r['cies_v2']:14.1f}{r['cies_ours']:13.1f}{r['cies_qibt']:9.1f}"
              f"   {r['cies_v2_matrices']:.2f}")
    worst = max(abs(r["tes_v2"] - r["tes_v2_published"]) for r in rows)
    print(f"\nCheck: v2 TES (1) recomputed from the matrices differs from the published values by at most "
          f"{worst:.2f} points.")

    args.out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    path = args.out / "table3.csv"
    path.write_text(",".join(keys) + "\n" + "\n".join(
        ",".join(r[k] if k == "country" else str(r[k]) if k == "receptors" else f"{r[k]:.4f}" for k in keys)
        for r in rows) + "\n")
    print(f"written {path}")


if __name__ == "__main__":
    main()
