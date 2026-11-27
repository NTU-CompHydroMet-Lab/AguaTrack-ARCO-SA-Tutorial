"""Fig. A4: this dataset and UTrack, 2008-2017, on the 0.5 deg grid of UTrack.

What it makes
  Top row, TES per receptor cell, counting land evaporation inside our domain: (a) this dataset, averaged
  to 0.5 deg; (b) UTrack; (c) (b) - (a) in percentage points.
  Bottom row, evaporation that later precipitates over the La Plata basin (HydroBASINS level 2,
  Pfafstetter code 64, red outline), per unit area of the source cell: (d) this dataset; (e) UTrack;
  (f) (e) - (d). The outermost ring of 0.5 deg cells is left blank. The central class of the difference
  panels is neutral.

Inputs
  --utrack-derived   comparison.npz (utrack_compare.py)
  --source-regions   the yearly source regions of every receptor: by default
                     derived/sources_by_region_yearly.nc, written by derive.py of this folder; the file of
                     the paper's own analysis, source_regions_1990_2019.npz, works too (utrack_common.py)
  --hybas            HydroBASINS level 2 for South America, shipped with this repository in
                     data/hybas_sa_lev02_v1c/

Output
  figures/output/FIGA4.pdf (or --out; the format follows the file extension)

Usage
  python utrack_plot.py
  python utrack_plot.py --out output/FIGA4.png

Cost
  About 20 s; the coastlines and borders of Natural Earth are downloaded by cartopy on first use.
"""
import argparse
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import cmcrameri.cm as cmc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import BoundaryNorm

from utrack_common import DEFAULT as SOURCE_REGIONS, load_source_regions

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PC = ccrs.PlateCarree()
LAT05 = 15.0 - 0.5 * np.arange(151)
LON05 = -90.0 + 0.5 * np.arange(131)
R = 6371e3


def main(C, S, hybas, out, dpi):
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 18, "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15})
    latE = np.r_[LAT05 + 0.25, LAT05[-1] - 0.25]
    lonE = np.r_[LON05 - 0.25, LON05[-1] + 0.25]
    A05 = (R * np.deg2rad(0.5)) ** 2 * np.cos(np.deg2rad(LAT05))[:, None] * np.ones((1, 131))

    # TES per cell, 0.5 degrees
    years = S["years"]
    sel = (years >= 2008) & (years <= 2017)
    w_rec = np.cos(np.deg2rad(S["tag_lat"]))
    reg = S["regions"][sel].sum(axis=0)
    num = reg[:, :14].sum(axis=1)
    den = (S["tagged_precip"][sel] * w_rec).sum(axis=0)
    ri = np.rint((15.0 - S["tag_lat"]) / 0.25).astype(int)
    rj = np.rint((S["tag_lon"] + 90.0) / 0.25).astype(int)

    def co(v):
        """Receptor values -> sum over the 0.25 deg cells of each 0.5 deg cell centred on the labels."""
        g = np.zeros((301, 261))
        g[ri, rj] = v
        f = np.pad(g, 1)
        w = (0.5, 1.0, 0.5)
        a = f[:-2] * w[0] + f[1:-1] * w[1] + f[2:] * w[2]
        a = a[:, :-2] * w[0] + a[:, 1:-1] * w[1] + a[:, 2:] * w[2]
        return a[::2, ::2]

    Wtag = C["Wtag"]
    fl = C["ut_flows"]
    land = Wtag >= 0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        t_ours = np.where(land, 100 * co(num) / co(den), np.nan)
        t_ut = np.where(land, 100 * fl[1] / fl[0], np.nan)
        s_ours = C["ours_05"] / A05 * 1000     # mm per year on the source cell
        s_ut = C["ut_05"] / A05 * 1000
    s_ours[[0, -1], :] = np.nan
    s_ours[:, [0, -1]] = np.nan
    s_ut[[0, -1], :] = np.nan
    s_ut[:, [0, -1]] = np.nan

    geom = [r.geometry for r in shpreader.Reader(str(hybas)).records() if r.attributes["PFAF_ID"] == 64][0]
    EXT = [-90, -25, -60, 15]
    fig = plt.figure(figsize=(17, 14.5))
    gs = fig.add_gridspec(2, 3, wspace=0.06, hspace=0.30, left=0.05, right=0.985, top=0.96, bottom=0.08)
    tl, sl = np.arange(0, 91, 10), np.arange(0, 801, 80)
    # Difference panels: a neutral class around zero, so that small differences of either sign read as none.
    dl = np.array([-40, -30, -20, -10, -2, 2, 10, 20, 30, 40.])
    ds = np.array([-400, -300, -200, -100, -20, 20, 100, 200, 300, 400.])
    specs = [(gs[0, 0], "(a) TES, this dataset", t_ours, cmc.batlow, tl, "neither", True),
             (gs[0, 1], "(b) TES, UTrack, land in our domain", t_ut, cmc.batlow, tl, "neither", False),
             (gs[0, 2], "(c) (b) − (a)", t_ut - t_ours, cmc.vik, dl, "both", False),
             (gs[1, 0], "(d) La Plata sources, this dataset", s_ours, cmc.batlow, sl, "max", True),
             (gs[1, 1], "(e) La Plata sources, UTrack", s_ut, cmc.batlow, sl, "max", False),
             (gs[1, 2], "(f) (e) − (d)", s_ut - s_ours, cmc.vik, ds, "both", False)]
    axs, ms = [], []
    for g, title, fld, cmap, lev, ext, left in specs:
        ax = fig.add_subplot(g, projection=PC)
        m = ax.pcolormesh(lonE, latE, fld, cmap=cmap, norm=BoundaryNorm(lev, 256, extend=ext), transform=PC, rasterized=True)
        ax.coastlines(resolution="50m", color="black", linewidth=0.7)
        ax.add_feature(cfeature.BORDERS, linewidth=0.35, edgecolor="gray")
        ax.set_extent(EXT, crs=PC)
        if title.startswith(("(d)", "(e)", "(f)")):
            ax.add_geometries([geom], PC, facecolor="none", edgecolor="#c00000", linewidth=1.4)
        gl = ax.gridlines(draw_labels=True, linewidth=0.0)
        gl.top_labels = gl.right_labels = False
        gl.left_labels, gl.bottom_labels = left, True
        gl.xlocator = mticker.FixedLocator(np.arange(-180, 181, 20))
        gl.ylocator = mticker.FixedLocator(np.arange(-90, 91, 20))
        gl.xlabel_style = gl.ylabel_style = {"size": 14}
        ax.text(0.0, 1.015, title, transform=ax.transAxes, fontsize=19, va="bottom", ha="left")
        axs.append(ax)
        ms.append(m)
    fig.canvas.draw()

    def cbar(group, m, ticks, label, h=0.012, gap=0.045):
        x0 = min(a.get_position().x0 for a in group)
        x1 = max(a.get_position().x1 for a in group)
        y0 = min(a.get_position().y0 for a in group)
        cax = fig.add_axes([x0 + 0.08 * (x1 - x0), y0 - gap, 0.84 * (x1 - x0), h])
        cb = fig.colorbar(m, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(label, fontsize=15)
        cb.ax.tick_params(labelsize=13)

    cbar(axs[:2], ms[0], tl, "TES, share of precipitation from land evaporation inside our domain (%)")
    cbar(axs[2:3], ms[2], [-40, -20, -2, 2, 20, 40], "percentage points")
    cbar(axs[3:5], ms[3], sl[::2], "evaporation that later precipitates over the basin (mm yr$^{-1}$ on the source cell)")
    cbar(axs[5:6], ms[5], [-400, -200, -20, 20, 200, 400], "mm yr$^{-1}$")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", **({"dpi": dpi} if out.suffix.lower() != ".pdf" else {}))
    print(f"written {out} ({int(C['files'])} months of UTrack)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--utrack-derived", type=Path, default=HERE / "derived" / "utrack")
    p.add_argument("--source-regions", type=Path, default=SOURCE_REGIONS)
    p.add_argument("--hybas", type=Path, default=REPO / "data" / "hybas_sa_lev02_v1c" / "hybas_sa_lev02_v1c.shp")
    p.add_argument("--out", type=Path, default=HERE / "output" / "FIGA4.pdf")
    p.add_argument("--dpi", type=int, default=110, help="for raster output only")
    a = p.parse_args()
    main(np.load(a.utrack_derived / "comparison.npz"), load_source_regions(a.source_regions), a.hybas, a.out, a.dpi)
