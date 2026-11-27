"""Table 5: partition of the tagged precipitation of the showcase regions.

What it makes: prints Table 5 (land inside the domain, ocean inside the domain, and no source location,
in % of the precipitation of each region and period) and writes figures/output/table5.csv. "No source
location" is the moisture that entered across the domain boundary, 100 % minus the tracked fraction.
All shares are area-weighted sums. The JJA rows (June to August) come from the monthly sums, with
e_track summed by month of evaporation and tagged_precip by month of precipitation.

Inputs: derived/sources_by_region_yearly.nc and derived/enso_box_monthly.nc (derive.py). Regions are
defined in common.py: three boxes by receptor cell centre, six cities by the nearest receptor, the La
Plata basin (HydroBASINS level 2, Pfafstetter 64) and all receptors.

Usage: python table5.py [--derived DIR] [--out DIR]
Cost: a few seconds.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ALL = C.YEARS


def shares(reg, den, idx):
    """Land, ocean and no-source shares (%) of the receptors idx, from summed regions and precipitation."""
    d = den[..., idx].sum()
    land = 100 * reg[..., idx, :C.OCEAN].sum() / d
    ocean = 100 * reg[..., idx, C.OCEAN].sum() / d
    return land, ocean, 100 - land - ocean


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", type=Path, default=C.DERIVED)
    ap.add_argument("--out", type=Path, default=C.OUTPUT)
    args = ap.parse_args()
    ds = C.load_derived(args.derived / "sources_by_region_yearly.nc")
    dm = xr.load_dataset(args.derived / "enso_box_monthly.nc")
    lat, lon = ds.tag_lat.values, ds.tag_lon.values
    years = ds.year.values
    reg_y = ds.e_track_by_region.values                                      # (year, receptor, region)
    den_y = ds.tagged_precip.values * np.cos(np.deg2rad(lat))                # (year, receptor)

    def yearly(idx, yrs):
        y = np.isin(years, list(yrs))
        return shares(reg_y[y], den_y[y], idx)

    month = dm.time.dt.month.values
    myear = dm.time.dt.year.values
    reg_m = dm.e_track_by_region.values                                      # (month, receptor, region)
    den_m = dm.tagged_precip.values * np.cos(np.deg2rad(dm.tag_lat.values))
    every = np.arange(dm.sizes["receptor"])

    def monthly(yrs, months):
        t = np.isin(myear, list(yrs)) & np.isin(month, list(months))
        return shares(reg_m[t], den_m[t], every)

    box = {n: C.box_receptors(lat, lon, b) for n, b in C.BOXES.items()}
    assert np.array_equal(box[C.ENSO_BOX], dm.receptor.values)
    city = {n: [C.nearest_receptor(lat, lon, *p)] for n, p in C.CITIES.items()}
    chile = C.ENSO_BOX
    rows = [("Serra do Mar box", "1990-2019", yearly(box["Serra do Mar box"], ALL)),
            ("", "2011", yearly(box["Serra do Mar box"], [2011])),
            ("Central Chile box", "1990-2009", yearly(box["Central Chile box"], range(1990, 2010))),
            ("", "2010-2019", yearly(box["Central Chile box"], range(2010, 2020)))]
    rows += [(n, "1990-2019", yearly(i, ALL)) for n, i in city.items()]
    rows += [(chile, "1997", yearly(box[chile], [1997])),
             ("", "1998", yearly(box[chile], [1998])),
             ("", "1990-2019", yearly(box[chile], ALL)),
             ("", "JJA 1997", monthly([1997], [6, 7, 8])),
             ("", "JJA 1998", monthly([1998], [6, 7, 8])),
             ("", "JJA, 1990-2019", monthly(ALL, [6, 7, 8])),
             ("La Plata basin", "1990-2019", yearly(np.flatnonzero(ds.in_laplata.values), ALL)),
             ("All receptors", "1990-2019", yearly(np.arange(lat.size), ALL))]

    print("Table 5. Partition of the tagged precipitation of the showcase regions (%)")
    print(f"{'Region':<26}{'Period':<16}{'Land in domain':>15}{'Ocean in domain':>16}{'No source':>11}")
    for name, period, (a, b, c) in rows:
        print(f"{name:<26}{period:<16}{a:15.1f}{b:16.1f}{c:11.1f}")
    print(f"\nReceptors: " + ", ".join(f"{n} {len(i)}" for n, i in box.items())
          + f", La Plata {int(ds.in_laplata.values.sum())}")
    for y in (1997, 1998):
        a, b, c = monthly([y], range(1, 13))
        print(f"Check: {chile}, {y}, from the monthly sums: {a:.1f} / {b:.1f} / {c:.1f}")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "table5.csv"
    with open(path, "w", newline="") as f:
        out, last = csv.writer(f), ""
        out.writerow(["region", "period", "land_in_domain", "ocean_in_domain", "no_source_location"])
        for name, period, v in rows:
            last = name or last
            out.writerow([last, period] + [f"{x:.4f}" for x in v])
    print(f"written {path}")


if __name__ == "__main__":
    main()
