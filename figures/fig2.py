"""Fig. 2: precipitationshed of the La Plata basin, 2001-2018, this dataset against WAM2layers v2.

What it makes: figures/output/FIG2 (PDF and PNG), three maps of the
cumulative moisture contribution ranked from the strongest source cell:
  (a) this dataset (0.25 deg), land sources only, normalised over them;
  (b) WAM2layers v2 of Link et al. (2020) (1.5 deg), land sources only (it tracks land evaporation only);
  (c) this dataset, land and ocean sources inside the domain, normalised over both.
The boxes in the panels give the shares of the basin's precipitation, which it also prints. The yearly
sums do not carry `losses`, so the share that crosses the domain boundary is computed here as 100 %
minus the land and ocean shares (1 - f): 24.5 %. Sect. 3.4 quotes 24.6 %, the boundary term of
`losses` summed from the daily store. Both round to the 25 % drawn in panel (c).

Inputs: derived/sources_by_region_yearly.nc (derive.py), derived/link_v2.npz (derive_link.py), and
HydroBASINS level 2 for the basin outline (--hybas, default ../data/hybas_sa_lev02_v1c/).
Usage: python fig2.py [--derived DIR] [--out DIR] [--hybas FILE]
Cost: under 10 seconds. Cartopy downloads the Natural Earth coastlines and borders on first use.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from table3 import period_sums  # noqa: E402

warnings.filterwarnings("ignore")
PERIOD = range(2001, 2019)


def cum_map(density, volume):
    """Cumulative contribution (%) of the source cells ranked by density, strongest first."""
    d, v = density.ravel(), volume.ravel()
    ok = np.isfinite(d) & (d > 0)
    o = np.argsort(d[ok])[::-1]
    out = np.full(d.shape, np.nan)
    out[np.nonzero(ok)[0][o]] = np.minimum(np.cumsum(v[ok][o]) / v[ok].sum() * 100, 100)
    return out.reshape(density.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", type=Path, default=C.DERIVED)
    ap.add_argument("--out", type=Path, default=C.OUTPUT)
    ap.add_argument("--hybas", type=Path, default=C.HYBAS)
    args = ap.parse_args()
    C.use_style()
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cmcrameri.cm as cmc
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    ds = C.load_derived(args.derived / "sources_by_region_yearly.nc")
    Lk = np.load(args.derived / "link_v2.npz")
    geom = C.laplata_geometry(args.hybas)
    PC = ccrs.PlateCarree()

    # this dataset, 0.25 deg
    land = ds.lsm.values.astype(bool)
    field = ds.laplata_e_track.sel(year=list(PERIOD)).values.sum(axis=0)   # mm on each source cell
    vol = field * np.cos(np.deg2rad(C.LAT))[:, None]
    ours_land = cum_map(np.where(land, field, np.nan), np.where(land, vol, 0))
    ours_all = cum_map(field, vol)
    latE, lonE = C.edges(C.LAT, 0.25), C.edges(C.LON, 0.25)

    # WAM2layers v2, 1.5 deg: land part of each source cell, density per land area
    lat15, lon15 = Lk["lat"], Lk["lon180"]
    rows = np.nonzero((lat15 <= 16.5) & (lat15 >= -61.5))[0]
    order = np.argsort(lon15)
    cols = order[(lon15[order] >= -94.5) & (lon15[order] <= -22.5)]

    def sa(v):
        return v.reshape(107, 240)[np.ix_(rows, cols)]

    latE15, lonE15 = C.edges(lat15[rows], 1.5), C.edges(lon15[cols], 1.5)
    lp_src, lf, src_row = Lk["lp_src"], Lk["lf"], Lk["src_row"]
    src_cell = src_row * 240 + np.rint(np.mod(Lk["src_lon"], 360) / 1.5).astype(int)
    dens_v2, vol_v2 = np.zeros(25680), np.zeros(25680)
    dens_v2[src_cell] = lp_src / np.maximum(Lk["A"][src_row] * lf, 1.0)
    vol_v2[src_cell] = lp_src
    v2_cum = sa(cum_map(np.where(dens_v2 > 0, dens_v2, np.nan), vol_v2))

    # shares of the basin's precipitation
    reg, den = period_sums(ds, PERIOD)
    lp = np.flatnonzero(ds.in_laplata.values)
    lpd = den[lp].sum()
    sh_land = 100 * reg[lp, :C.OCEAN].sum() / lpd
    sh_ocean = 100 * reg[lp, C.OCEAN].sum() / lpd
    sh_bound = 100 - sh_land - sh_ocean
    print(f"La Plata, {len(lp)} receptors, 2001-2018: land in domain {sh_land:.1f} %, ocean in domain "
          f"{sh_ocean:.1f} %, across the boundary {sh_bound:.1f} %; WAM2layers v2: land {Lk['laplata'][0]:.1f} % "
          f"({Lk['laplata'][1]:.1f} % inside our domain)")

    lev = np.arange(0, 101, 10)
    norm = BoundaryNorm(lev, 256)
    fig = plt.figure(figsize=(18, 8.4))
    gs = fig.add_gridspec(1, 3, wspace=0.05, left=0.03, right=0.99, top=0.90, bottom=0.17)
    panels = [("(a) this dataset, land sources (0.25°)", lonE, latE, ours_land,
               f"land in domain {sh_land:.0f} % of precipitation"),
              ("(b) WAM2layers v2, land sources (1.5°)", lonE15, latE15, v2_cum,
               f"land {Lk['laplata'][0]:.0f} % of precipitation ({Lk['laplata'][1]:.0f} % inside our domain)"),
              ("(c) this dataset, land and ocean sources", lonE, latE, ours_all,
               f"land {sh_land:.0f} %, ocean {sh_ocean:.0f} %, beyond the domain {sh_bound:.0f} %")]
    for k, (title, xe, ye, fld, note) in enumerate(panels):
        ax = fig.add_subplot(gs[k], projection=PC)
        pm = ax.pcolormesh(xe, ye, fld, cmap=cmc.batlowW, norm=norm, transform=PC, rasterized=True)
        ax.add_geometries([geom], crs=PC, facecolor="none", edgecolor="red", linewidth=1.4, zorder=5)
        C.style(ax, left=k == 0, bottom=True, step=20)
        C.tag(ax, title)
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=12.5, color=C.INK, va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d1d5db"))
        ins = ax.inset_axes([0.53, 0.06, 0.45, 0.33], projection=PC)
        ins.pcolormesh(xe, ye, fld, cmap=cmc.batlowW, norm=norm, transform=PC, rasterized=True)
        ins.add_geometries([geom], crs=PC, facecolor="none", edgecolor="red", linewidth=1.0, zorder=5)
        ins.coastlines(resolution="50m", linewidth=0.5)
        ins.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="gray")
        ins.set_extent([-72, -56, -34, -20], crs=PC)
    cba = fig.add_axes([0.30, 0.09, 0.40, 0.022])
    cb = fig.colorbar(pm, cax=cba, orientation="horizontal", ticks=lev)
    cb.set_label("Cumulative moisture contribution (%), normalised over the sources shown")
    C.save(fig, "FIG2", args.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
