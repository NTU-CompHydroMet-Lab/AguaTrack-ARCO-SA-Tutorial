"""Fig. A2: the two numerical terms of the tagged-moisture budget, 1990-2019.

What it makes
  (a) interior losses and gains per year, as a share of the tagged precipitation of all receptors,
      with the 0.002 % quoted in Sect. 3.2 of the paper as a dashed line;
  (b) gains per receptor cell over 1990-2019, as a share of that receptor's precipitation, with the
      source cells that create 90 % of all gains circled;
  (c) interior losses per receptor cell, same unit. Drawn are the receptors with a clipping of their
      own (`clipped` of closure_summarise.py); the loss that every receptor shares on 9 August 2018
      does not depend on the receptor and alone does not put a receptor on the map.

Inputs
  --closure-dir with all_years_gains.npz and per_receptor_totals.npz (closure_summarise.py)

Output
  figures/output/FIGA2.pdf (or --out; the format follows the file extension)

The paper uses the Carlito font (metric-compatible with Calibri; Debian/Ubuntu package
fonts-crosextra-carlito). If matplotlib cannot find it, the figure falls back to DejaVu Sans with a
warning, and the text widths change slightly. --font-dir points to a folder that holds Carlito-*.ttf.

Usage
  python closure_plot.py
  python closure_plot.py --closure-dir derived/closure --out output/FIGA2.png

Cost
  A few seconds; the coastlines and borders of Natural Earth are downloaded by cartopy on first use.
"""
import argparse
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmcrameri.cm as cmc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
INK, ACCENT, GOLD, MUTED, RED = "#0B2545", "#1E6091", "#C9A227", "#5B6A82", "#B42318"
FONT_DIRS = [Path("/usr/share/fonts/truetype/crosextra"), Path("/usr/share/fonts/crosextra"),
             Path("/usr/share/fonts/google-carlito-fonts"), Path("/usr/share/fonts/TTF")]


def carlito(font_dir=None):
    """Register Carlito with matplotlib and return the family to use."""
    for d in ([Path(font_dir)] if font_dir else []) + FONT_DIRS:
        for f in sorted(d.glob("Carlito-*.ttf")):
            font_manager.fontManager.addfont(str(f))
    try:
        font_manager.findfont("Carlito", fallback_to_default=False)
        return "Carlito"
    except ValueError:
        warnings.warn("Carlito not found; using DejaVu Sans (text widths differ slightly from the paper)")
        return "DejaVu Sans"


def main(closure_dir, out, font_dir):
    warnings.filterwarnings("ignore", module="cartopy")
    plt.rcParams.update({"font.family": carlito(font_dir), "font.size": 22, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    A = np.load(closure_dir / "all_years_gains.npz")
    P = np.load(closure_dir / "per_receptor_totals.npz")
    years, tag_lat, tag_lon = A["years"], A["tag_lat"], A["tag_lon"]
    if "yearly_gains" in A.files:
        g_year = A["yearly_gains"]
    else:                                   # older summaries: recompute from the yearly files
        w_rec = np.cos(np.deg2rad(tag_lat))
        g_year = np.array([
            100 * np.load(closure_dir / f"gains_{y}.npz")["terms"][:, :5].sum()
            / (np.load(closure_dir / f"tagged_precip_{y}.npy") * w_rec).sum() for y in years])
    l_year = P["yearly_interior"]
    g_tot = 100 * A["gains"].sum() / A["den"].sum()
    l_tot = 100 * P["interior"].sum() / P["den"].sum()
    g_frac = 100 * A["gains"] / A["den"]
    l_frac = 100 * P["interior"] / P["den"]
    clipped = P["clipped"]

    lat = np.linspace(15.0, -60.0, 301)
    lon = np.linspace(-90.0, -25.0, 261)
    grid = np.full((301, 261), np.nan)
    grid[np.rint((15.0 - tag_lat) / 0.25).astype(int), np.rint((tag_lon + 90.0) / 0.25).astype(int)] = g_frac
    gw = A["gains_field"] * np.cos(np.deg2rad(lat))[:, None]
    order = np.argsort(-gw.ravel())
    n90 = np.searchsorted(np.cumsum(gw.ravel()[order]) / gw.sum(), 0.9) + 1
    hot = np.array([divmod(j, 261) for j in order[:n90]])

    NORM = LogNorm(1e-5, 3)
    EXTENT = [-83, -33, -57, 14]
    fig = plt.figure(figsize=(13.8, 6.2))

    # (a) per year
    ax = fig.add_axes([0.066, 0.145, 0.272, 0.733])
    ax.axhline(2.0, color=RED, lw=2, ls=(0, (5, 3)))
    ax.text(years[-1] + 1.5, 2.0, "0.002 %", color=RED, va="center", ha="left", fontsize=19, linespacing=1.05,
            clip_on=False)
    ax.plot(years, l_year * 1e3, color=INK, lw=2.2, marker="o", ms=6, label=f"interior losses  {l_tot:.4f} %")
    ax.plot(years, g_year * 1e3, color=ACCENT, lw=2.2, marker="s", ms=5.5, label=f"gains  {g_tot:.4f} %")
    ax.set_ylabel("share of tagged precipitation  (10$^{-3}$ %)", fontsize=21)
    ax.set_xlim(years[0] - 0.8, years[-1] + 0.8)
    ax.set_ylim(0, 6.6)
    ax.set_xticks([1990, 2000, 2010, 2019])
    leg = ax.legend(loc="upper left", frameon=False, fontsize=20, handlelength=1.4, borderaxespad=0.2, labelspacing=0.25,
                    title="share over 1990–2019", title_fontsize=18, alignment="left")
    leg.get_title().set_color(MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("(a) all receptors, per year", loc="left", fontsize=23, pad=10)

    # (b) gains per receptor, with the source cells that create 90 % of all gains
    axm = fig.add_axes([0.440, 0.13, 0.232, 0.76], projection=ccrs.PlateCarree())
    pm = axm.pcolormesh(lon, lat, np.clip(grid, 1e-5, None), norm=NORM, cmap=cmc.lajolla_r, shading="nearest",
                        transform=ccrs.PlateCarree(), rasterized=True)
    axm.coastlines(resolution="50m", color="black", linewidth=0.7)
    axm.add_feature(cfeature.BORDERS, linewidth=0.35, edgecolor="gray")
    axm.scatter(lon[hot[:, 1]], lat[hot[:, 0]], s=110, facecolors="none", edgecolors=ACCENT, linewidths=1.8,
                transform=ccrs.PlateCarree(), zorder=5)
    axm.set_extent(EXTENT, crs=ccrs.PlateCarree())
    axm.set_title("(b) gains", loc="left", fontsize=23, pad=10)

    # (c) interior losses at the receptors with a clipping of their own
    axl = fig.add_axes([0.684, 0.13, 0.232, 0.76], projection=ccrs.PlateCarree())
    axl.add_feature(cfeature.LAND, facecolor="#EEF1F5", edgecolor="none")
    axl.coastlines(resolution="50m", color="black", linewidth=0.7)
    axl.add_feature(cfeature.BORDERS, linewidth=0.35, edgecolor="gray")
    o = np.argsort(l_frac[clipped])
    axl.scatter(tag_lon[clipped][o], tag_lat[clipped][o], c=l_frac[clipped][o], norm=NORM, cmap=cmc.lajolla_r,
                s=10 + 34 * np.clip(np.log10(l_frac[clipped][o] / 1e-4) / 4.4, 0, 1), edgecolors=INK, linewidths=0.3,
                transform=ccrs.PlateCarree(), zorder=5)
    axl.set_extent(EXTENT, crs=ccrs.PlateCarree())
    axl.set_title("(c) interior losses", loc="left", fontsize=23, pad=10)

    cax = fig.add_axes([0.922, 0.16, 0.011, 0.70])
    cb = fig.colorbar(pm, cax=cax)
    cb.set_label("% of the receptor's precipitation", fontsize=20)
    cb.ax.tick_params(labelsize=19)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(f"written {out}")
    print(f"gains: {years[0]}-{years[-1]} {g_tot:.3e} %, yearly {g_year.min():.2e} to {g_year.max():.2e} %, "
          f"{n90} source cells hold 90 %, receptor max {g_frac.max():.3f} % at lat {tag_lat[g_frac.argmax()]:.2f} "
          f"lon {tag_lon[g_frac.argmax()]:.2f}")
    print(f"interior losses: {l_tot:.3e} %, yearly {l_year.min():.2e} to {l_year.max():.2e} %, {clipped.sum()} receptors "
          f"drawn, receptor max {l_frac.max():.2f} % at lat {tag_lat[l_frac.argmax()]:.2f} lon {tag_lon[l_frac.argmax()]:.2f}")
    for a, b in hot:
        print(f"  gains source cell lat {lat[a]:.2f} lon {lon[b]:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closure-dir", type=Path, default=HERE / "derived" / "closure")
    p.add_argument("--out", type=Path, default=HERE / "output" / "FIGA2.pdf")
    p.add_argument("--font-dir", type=Path, default=None, help="folder with Carlito-*.ttf")
    a = p.parse_args()
    main(a.closure_dir, a.out, a.font_dir)
