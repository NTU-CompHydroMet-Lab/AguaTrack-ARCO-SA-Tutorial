"""Fig. A3: TES of WAM2layers v2 and of this dataset, 2001-2018, split into a domain effect and a remainder.

What it makes: figures/output/FIGA3 (PDF and PNG), six panels:
  (a) WAM2layers v2 as published, counting land evaporation from all land on Earth;
  (b) WAM2layers v2 counting land inside our tracking domain only;
  (c) this dataset aggregated to the 1.5 deg grid of WAM2layers v2 (cells with at least 9 of their
      36 receptors);
  (d) the domain effect, (a) - (b), and (e) the remainder, (b) - (c), in percentage points;
  (f) the 13 countries of Table 3: triangle (a), square (b), dot (c).
TES is the share of precipitation that evaporated from land, area-weighted.

Inputs: derived/sources_by_region_yearly.nc (derive.py) and derived/link_v2.npz (derive_link.py);
the country values come from table3.py.
Usage: python figA3.py [--derived DIR] [--out DIR]
Cost: under 10 seconds. Cartopy downloads the Natural Earth coastlines and borders on first use.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from table3 import PERIOD, compute, period_sums  # noqa: E402

warnings.filterwarnings("ignore")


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

    ds = C.load_derived(args.derived / "sources_by_region_yearly.nc")
    Lk = np.load(args.derived / "link_v2.npz")
    # Country values for panel (f), rounded to 0.01 points as in the manuscript figure (well below a pixel).
    tab = {r["country"]: {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}
           for r in compute(args.derived)}
    PC = ccrs.PlateCarree()

    # this dataset aggregated onto the 1.5 deg cells (cells holding at least 9 of 36 receptors)
    reg, den = period_sums(ds, PERIOD)
    land_in = reg[:, :C.OCEAN].sum(axis=1)
    ci, cj = C.link_index(ds.tag_lat.values, ds.tag_lon.values)
    cell = ci * 240 + cj
    num1, den1, n1 = (np.bincount(cell, weights=x, minlength=25680) for x in (land_in, den, np.ones_like(den)))
    ours15 = np.where(n1 >= 9, 100 * num1 / np.where(den1 > 0, den1, np.nan), np.nan)

    P = Lk["P"]
    land_cell = Lk["cell_type"] == 1
    v2_glob = np.where(land_cell, 100 * Lk["lf_all"] / P, np.nan)
    v2_dom = np.where(land_cell, 100 * Lk["lf_dom"] / P, np.nan)
    lat15, lon15 = Lk["lat"], Lk["lon180"]
    rows = np.nonzero((lat15 <= 16.5) & (lat15 >= -61.5))[0]
    order = np.argsort(lon15)
    cols = order[(lon15[order] >= -94.5) & (lon15[order] <= -22.5)]

    def sa(v):
        return v.reshape(107, 240)[np.ix_(rows, cols)]

    latE15, lonE15 = C.edges(lat15[rows], 1.5), C.edges(lon15[cols], 1.5)
    in_dom = ((lat15[rows][:, None] <= 15) & (lat15[rows][:, None] >= -60)
              & (lon15[cols][None, :] >= -90) & (lon15[cols][None, :] <= -25))
    maps = {"a": np.where(in_dom, sa(v2_glob), np.nan), "b": np.where(in_dom, sa(v2_dom), np.nan),
            "d": sa(ours15)}
    maps["c"] = maps["a"] - maps["b"]
    maps["e"] = maps["b"] - maps["d"]

    EXT2 = [-86, -32, -57, 14]
    fig = plt.figure(figsize=(17, 14))
    gs = fig.add_gridspec(2, 3, wspace=0.06, hspace=0.30, left=0.05, right=0.985, top=0.96, bottom=0.08)
    tes_lev, dom_lev, rem_lev = np.arange(0, 81, 10), np.arange(0, 12.6, 2.5), np.arange(-15, 15.1, 5)
    specs = [("a", gs[0, 0], "(a) v2, global domain (as published)", cmc.batlow, tes_lev, "max"),
             ("b", gs[0, 1], "(b) v2, only land inside our domain", cmc.batlow, tes_lev, "max"),
             ("d", gs[0, 2], "(c) this dataset, aggregated to 1.5°", cmc.batlow, tes_lev, "max"),
             ("c", gs[1, 0], "(d) domain effect = (a) − (b)", cmc.lajolla_r, dom_lev, "max"),
             ("e", gs[1, 1], "(e) remainder = (b) − (c)", cmc.vik, rem_lev, "both")]
    axes, mesh = {}, {}
    for key, g, title, cmap, lev, ext in specs:
        ax = fig.add_subplot(g, projection=PC)
        mesh[key] = ax.pcolormesh(lonE15, latE15, maps[key], cmap=cmap, norm=BoundaryNorm(lev, 256, extend=ext),
                                  transform=PC, rasterized=True)
        C.style(ax, left=key in "ac", bottom=True, ext=EXT2, step=20)
        C.tag(ax, title)
        axes[key] = ax
    fig.canvas.draw()

    def cbar_under(axs, m, ticks, label, h=0.012, gap=0.045):
        x0 = min(ax.get_position().x0 for ax in axs)
        x1 = max(ax.get_position().x1 for ax in axs)
        y0 = min(ax.get_position().y0 for ax in axs)
        cax = fig.add_axes([x0 + 0.1 * (x1 - x0), y0 - gap, 0.8 * (x1 - x0), h])
        cb = fig.colorbar(m, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(label, fontsize=15)
        cb.ax.tick_params(labelsize=14)

    cbar_under([axes["a"], axes["b"], axes["d"]], mesh["a"], tes_lev, "TES, share of precipitation from land evaporation (%)")
    cbar_under([axes["c"]], mesh["c"], dom_lev[::2], "land outside our domain (percentage points)")
    cbar_under([axes["e"]], mesh["e"], rem_lev, "v2 in domain minus this dataset (points)")

    axf = fig.add_subplot(gs[1, 2])
    names = sorted(tab, key=lambda n: tab[n]["domain_effect"])
    y = np.arange(len(names))
    for i, n in enumerate(names):
        t = tab[n]
        axf.plot([min(t["tes_ours"], t["tes_v2_dom"], t["tes_v2"]), max(t["tes_ours"], t["tes_v2_dom"], t["tes_v2"])],
                 [i, i], color="#d1d5db", lw=2, zorder=1)
    axf.scatter([tab[n]["tes_ours"] for n in names], y, s=55, color=C.INK, zorder=5, label="this dataset")
    axf.scatter([tab[n]["tes_v2_dom"] for n in names], y, s=70, facecolor="white", edgecolor="#2563eb", lw=2,
                marker="s", zorder=4, label="v2, our domain only")
    axf.scatter([tab[n]["tes_v2"] for n in names], y, s=80, color="#c2410c", marker="^", zorder=3, label="v2, published")
    axf.set_yticks(y, names, fontsize=14)
    axf.set_xlabel("TES, 2001–2018 (%)", fontsize=16)
    axf.set_xlim(0, 70)
    axf.set_ylim(-0.6, len(names) - 0.4)
    axf.grid(axis="x", color="#e5e7eb", lw=0.8)
    for s_ in ("top", "right"):
        axf.spines[s_].set_visible(False)
    axf.legend(loc="lower left", bbox_to_anchor=(0.1, 0.0), fontsize=12.5, frameon=False, handletextpad=0.3,
               borderaxespad=0.0)
    C.tag(axf, "(f) Table 3 countries, area-weighted")
    pos = axf.get_position()
    axf.set_position([pos.x0 + 0.075, pos.y0, pos.width - 0.075, pos.height])   # room for the country names
    C.save(fig, "FIGA3", args.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
