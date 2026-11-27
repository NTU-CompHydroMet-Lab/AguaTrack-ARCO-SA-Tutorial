"""Fig. 1 and Fig. A1: precipitation recycling ratio and tracked fraction of every receptor cell, 1990-2019.

What it makes, in figures/output/ (PDF and PNG):
  FIG1    e_track summed over the land cells inside the domain, divided by the
          precipitation of the receptor (tagged_precip), area-weighted 30-year sums
  FIGA1   the same over all source cells inside the domain, land and ocean (f);
          100 % - f entered the domain across its boundary
It also prints a short summary of both fields. The domain-wide values (59.8 % tracked, 40.2 % across
the boundary) are in the last row of Table 5 (table5.py).

Inputs: derived/tracked_fraction_1990_2019.nc (derive.py).
Usage: python fig1_figA1.py [--derived DIR] [--out DIR]
Cost: under 10 seconds. Cartopy downloads the Natural Earth coastlines and borders on first use.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

warnings.filterwarnings("ignore")


def grid025(tag_lat, tag_lon, v):
    """Put one value per receptor on the 0.25 deg grid of the dataset (NaN where there is no receptor)."""
    iy = np.rint((15.0 - tag_lat) / 0.25).astype(int)
    ix = np.rint((tag_lon + 90.0) / 0.25).astype(int)
    g = np.full((C.NLAT, C.NLON), np.nan)
    g[iy, ix] = v
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", type=Path, default=C.DERIVED)
    ap.add_argument("--out", type=Path, default=C.OUTPUT)
    args = ap.parse_args()
    C.use_style()
    import cartopy.crs as ccrs
    import cmcrameri.cm as cmc
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    tf = xr.load_dataset(args.derived / "tracked_fraction_1990_2019.nc")
    lat, lon = tf.tag_lat.values, tf.tag_lon.values
    R30 = grid025(lat, lon, tf.land_share.values)
    F30 = grid025(lat, lon, tf.tracked_fraction.values)
    latE, lonE = C.edges(C.LAT, 0.25), C.edges(C.LON, 0.25)
    PC = ccrs.PlateCarree()

    for name, field, label, levels in [
            ("FIG1", R30, "Precipitation recycling ratio,\nland inside the domain (%)", np.arange(0, 81, 10)),
            ("FIGA1", np.clip(F30, 0, 100), "Tracked fraction (%)", np.arange(0, 101, 10))]:
        fig, ax = plt.subplots(figsize=(8.2, 9.4), subplot_kw={"projection": PC})
        pm = ax.pcolormesh(lonE, latE, field, cmap=cmc.batlow,
                           norm=BoundaryNorm(levels, 256, extend="max" if levels[-1] < 100 else "neither"),
                           transform=PC, rasterized=True)
        C.style(ax)
        cb = fig.colorbar(pm, ax=ax, orientation="horizontal", pad=0.06, shrink=0.92, ticks=levels)
        cb.set_label(label)
        C.save(fig, name, args.out, dpi=170)
        plt.close(fig)
    f = tf.tracked_fraction.values
    print(f"receptors {f.size}; tracked fraction 5th-95th percentile {np.percentile(f, 5):.1f}-"
          f"{np.percentile(f, 95):.1f} %; land share median {np.median(tf.land_share.values):.1f} %")


if __name__ == "__main__":
    main()
