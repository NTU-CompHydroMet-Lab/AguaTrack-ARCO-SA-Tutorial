"""Build the receptor list of the dataset, receptors.csv, from the land mask.

A receptor is one whole 0.25 degree cell of the tracking grid (90 W to 25 W, 60 S to 15 N) whose centre
lies on land in the 1 km land-water grid of the GLOBE digital elevation model, as returned by the
package global-land-mask v1.0.0, which looks up the nearest grid point. No threshold on the land fraction
is applied. The northernmost row, at 15 N, is left out: WAM2layers removes the tagged moisture on the
outermost ring of the domain at every time step, so a receptor there would have no attributed sources.
The receptors are ordered by descending latitude and then ascending longitude, and numbered from 0 as
the tagging_mask index of the stores (Sect. 2.4 of the data paper).

    pip install global-land-mask==1.0.0 numpy pandas
    python make_receptors.py                      # writes receptors.csv
    python make_receptors.py --check receptors.csv  # compares with an existing list
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from global_land_mask import globe

LAT = np.round(np.arange(15.0, -60.0 - 0.125, -0.25), 2)   # 301 rows, descending, as in the stores
LON = np.round(np.arange(-90.0, -25.0 + 0.125, 0.25), 2)   # 261 columns, ascending


def receptors() -> pd.DataFrame:
    lon2d, lat2d = np.meshgrid(LON, LAT)
    land = globe.is_land(lat2d, lon2d)
    land[0, :] = False                                     # the row at 15 N
    iy, ix = np.nonzero(land)                              # row-major: latitude first, then longitude
    return pd.DataFrame({"tagging_mask": np.arange(iy.size),
                         "tag_lat": LAT[iy], "tag_lon": LON[ix]})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("receptors.csv"))
    parser.add_argument("--check", type=Path, help="compare with this receptor list instead of writing one")
    args = parser.parse_args()

    table = receptors()
    if args.check:
        other = pd.read_csv(args.check)
        same = (len(other) == len(table)
                and (other["tagging_mask"].to_numpy() == table["tagging_mask"].to_numpy()).all()
                and np.allclose(other["tag_lat"], table["tag_lat"]) and np.allclose(other["tag_lon"], table["tag_lon"]))
        print(f"{len(table)} receptors built, {len(other)} in {args.check.name}: {'identical' if same else 'DIFFERENT'}")
        raise SystemExit(0 if same else 1)
    table.to_csv(args.out, index=False, float_format="%.2f")
    print(f"{len(table)} receptors written to {args.out}")


if __name__ == "__main__":
    main()
