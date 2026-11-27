"""Step 5: figures of the resolution test, among them Fig. A5 of the paper.

WAM2layers v3.3.1 with the ERA5 input block-averaged to 0.5, 1 and 1.5 deg, every coarse cell tagged
separately as in the published 0.25 deg dataset, regions summed by receptor share. Reads what
compare.py writes: {work}/results/{period}/metrics.csv and fields_{grid}.nc, and the published
reference {work}/reference/{period}.nc. Writes the figures into the same results folder:

  resolution_{period}_countries.(pdf|png)    TES and tracked fraction per region at every grid, and the
                                             change in TES beside the remainder of Table 3a
  resolution_{period}_maps_{grid}.(pdf|png)  source fields of La Plata and Peru, 0.25 deg and one coarse
                                             grid, one file per coarse grid (the 1.5 deg one is Fig. A5)
  resolution_{period}_differences.(pdf|png)  coarse minus 0.25 deg for La Plata and Peru at 0.5, 1, 1.5 deg

Every map shows the same area: the domain without the outermost ring of cells of the coarsest grid,
where moisture leaves the domain, so that no panel has an empty strip along its edge.

    python plot_resolution.py --period 2001-2018
Grids without results are left out, so the script also runs on a partial set. Needs cartopy,
cmcrameri, regionmask and pyshp.
"""
import argparse
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmcrameri.cm as cmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402

from common import COUNTRIES, FINE_LAT, FINE_LON, HYBAS, PERIODS, WORK, axes, res_name, slug, to_fine  # noqa: E402
from compare import REMAINDER3A  # noqa: E402

PC = ccrs.PlateCarree()
# ordinal blue ramp (validated: monotone lightness, one hue, light end 2.06:1), finest light, coarsest dark
SHADE = {0.25: "#86b6ef", 0.5: "#3987e5", 1.0: "#1c5cab", 1.5: "#0d366b"}
GREY, INK, GRID = "#8a8984", "#0b0b0b", "#e1e0d9"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})


def label(res):
    return "0.25° (published)" if res == 0.25 else f"{res:g}°"


def edges(centres, step):
    return np.r_[centres - step / 2, centres[-1] + step / 2] if centres[1] > centres[0] else \
        np.r_[centres + step / 2, centres[-1] - step / 2]


def nice_levels(values, n=10):
    top = np.nanpercentile(values, 99.5)
    exp = 10 ** np.floor(np.log10(top / n))
    step = min((s * exp for s in (1, 2, 2.5, 5, 10) if s * exp * n >= top), default=10 * exp)
    return np.arange(0, step * n + step / 2, step)


def diff_levels(values):
    top = np.nanpercentile(np.abs(values), 99.5)
    exp = 10 ** np.floor(np.log10(top))
    big = np.ceil(top / exp) * exp
    small = big / 20   # neutral class: differences under 5 % of the range read as none
    return np.array([-big, -0.75 * big, -0.5 * big, -0.25 * big, -small, small,
                     0.25 * big, 0.5 * big, 0.75 * big, big])


def outlines():
    import cartopy.io.shapereader as shpreader
    import regionmask
    laplata = [r.geometry for r in shpreader.Reader(str(HYBAS)).records() if r.attributes["PFAF_ID"] == 64][0]
    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_50
    peru = dict(zip(countries.names, countries.polygons))["Peru"]
    return {"la_plata": laplata, "peru": peru}


class Results:
    """Metrics and source fields (mm per year on the source cell) of one period."""

    def __init__(self, period, work):
        self.period = period
        self.label = period.replace("-", "–")                         # en dash for display
        first, last = PERIODS[period]["years"]
        self.years = last - first + 1
        self.out = out = work / "results" / period
        self.table = pd.read_csv(out / "metrics.csv")
        self.table["grid"] = self.table["grid"].astype(float)
        self.resolutions = sorted(r for r in self.table["grid"].unique() if r != 0.25)
        self.fields = {r: xr.open_dataset(out / f"fields_{res_name(r)}.nc").load()
                       for r in self.resolutions}
        with xr.open_dataset(work / "reference" / f"{period}.nc") as ds:
            self.ref = ds.load()

    def precip(self, region, res):
        row = self.table[(self.table.region == region) & (self.table.grid == res)]
        return float(row["P_km3"].iloc[0]) * 1e12                  # kg

    def run_field(self, region, res):
        return self.fields[res].run.sel(region=region).values * self.precip(region, res) / self.years

    def published_on(self, region, res):
        """The published field averaged to the coarse grid."""
        return self.fields[res].published.sel(region=region).values * self.precip(region, 0.25) / self.years

    def published_fine(self, region):
        r = list(self.ref.region.values).index(region)
        return to_fine(self.ref.e_track.values[r]) / self.years

    def pivot(self, quantity):
        return self.table.pivot(index="region", columns="grid", values=quantity)


def countries(res):
    names = {slug(c): c for c in COUNTRIES} | {"la_plata": "La Plata basin"}
    order = [slug(c) for c in COUNTRIES] + ["la_plata"]
    tes, f = res.pivot("TES").loc[order], res.pivot("f").loc[order]
    order = list(tes.sort_values(0.25).index)                       # sorted by published TES
    tes, f = tes.loc[order], f.loc[order]
    grids = [0.25] + res.resolutions
    y = np.arange(len(order))

    fig, axs = plt.subplots(1, 3, figsize=(18, 9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, data, title in ((axs[0], tes, "(a) TES"), (axs[1], f, "(b) Tracked fraction f")):
        lo, hi = data[grids].min(axis=1), data[grids].max(axis=1)
        ax.hlines(y, lo, hi, color=GREY, linewidth=2, zorder=1)
        for g in grids:
            ax.scatter(data[g], y, s=80, color=SHADE[g], edgecolor="white", linewidth=1.5, zorder=3,
                       label=label(g))
        ax.set_title(title, loc="left")
        ax.set_xlabel("% of precipitation")

    remainder = pd.Series({n: REMAINDER3A[n] for n in order if n in REMAINDER3A})   # as printed in Table 3a
    ax = axs[2]
    ry = [yi for yi, n in zip(y, order) if n in remainder.index]
    ax.barh(ry, remainder.loc[[n for n in order if n in remainder.index]].values, height=0.6,
            color="#d9d8d3", label="Table 3a remainder, 2001–2018", zorder=1)
    for g in res.resolutions:
        ax.scatter(tes[g] - tes[0.25], y, s=80, color=SHADE[g], edgecolor="white", linewidth=1.5, zorder=3,
                   label=f"{g:g}° minus 0.25°, {res.label}")
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_title("(c) Change in TES", loc="left")
    ax.set_xlabel("percentage points")
    for a in axs:
        a.grid(axis="x", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    axs[0].set_yticks(y, [names[n] for n in order])
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False, ncol=2)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False, ncol=1)
    save(fig, f"resolution_{res.period}_countries")


def inner_extent(res):
    """West, east, south, north edges of the grid without its outermost ring of cells."""
    lat, lon = axes(res)
    return [lon[1] - res / 2, lon[-2] + res / 2, lat[-2] - res / 2, lat[1] + res / 2]


def draw_map(fig, spec, lat, lon, step, field, cmap, levels, extend, title, geom, left_labels):
    ax = fig.add_subplot(spec, projection=PC)
    m = ax.pcolormesh(edges(lon, step), edges(lat, step), field, cmap=cmap,
                      norm=BoundaryNorm(levels, 256, extend=extend), transform=PC, rasterized=True)
    ax.coastlines(resolution="50m", color="black", linewidth=0.7)
    ax.add_feature(cfeature.BORDERS, linewidth=0.35, edgecolor="gray")
    ax.add_geometries([geom], PC, facecolor="none", edgecolor="#c00000", linewidth=1.4)
    ax.set_extent(EXT, crs=PC)   # set in main: the area inside the ring of the coarsest grid
    gl = ax.gridlines(draw_labels=True, linewidth=0.0)
    gl.top_labels = gl.right_labels = False
    gl.left_labels = left_labels
    gl.xlocator = mticker.FixedLocator(np.arange(-180, 181, 20))
    gl.ylocator = mticker.FixedLocator(np.arange(-90, 91, 20))
    gl.xlabel_style = gl.ylabel_style = {"size": 13}
    ax.text(0.0, 1.015, title, transform=ax.transAxes, fontsize=17, va="bottom", ha="left")
    return ax, m


def blank_ring(field):
    field = field.copy()
    field[[0, -1], :] = np.nan
    field[:, [0, -1]] = np.nan
    return field


def maps(res, coarse):
    geoms = outlines()
    lat_c, lon_c = axes(coarse)
    fig = plt.figure(figsize=(17, 14.5))
    gs = fig.add_gridspec(2, 3, wspace=0.06, hspace=0.30, left=0.05, right=0.985, top=0.96, bottom=0.08)
    letters = iter("abcdef")
    for r, (region, name) in enumerate([("la_plata", "La Plata basin"), ("peru", "Peru")]):
        fine = blank_ring(res.published_fine(region))
        run = blank_ring(res.run_field(region, coarse))
        diff = run - res.published_on(region, coarse)
        levels = nice_levels(np.r_[fine.ravel(), run.ravel()])
        dlev = diff_levels(diff)
        group = []
        for c, (la, lo, step, fld, cmap, lev, ext, title) in enumerate([
                (FINE_LAT, FINE_LON, 0.25, fine, cmc.batlow, levels, "max", f"{name} sources, 0.25°"),
                (lat_c, lon_c, coarse, run, cmc.batlow, levels, "max", f"{name} sources, {coarse:g}°"),
                (lat_c, lon_c, coarse, diff, cmc.vik, dlev, "both", f"{coarse:g}° minus 0.25°")]):
            ax, m = draw_map(fig, gs[r, c], la, lo, step, fld, cmap, lev, ext, f"({next(letters)}) {title}",
                             geoms[region], c == 0)
            group.append((ax, m, lev))
        fig.canvas.draw()
        colorbar(fig, [g[0] for g in group[:2]], group[0][1], group[0][2][::2],
                 f"evaporation that precipitates over the region (mm yr$^{{-1}}$ on the source cell), {res.label}")
        big = group[2][2][-1]
        colorbar(fig, [group[2][0]], group[2][1], [-big, -big / 2, 0, big / 2, big], "mm yr$^{-1}$")
    save(fig, f"resolution_{res.period}_maps_{res_name(coarse)}")


def differences(res):
    geoms = outlines()
    n = len(res.resolutions)
    fig = plt.figure(figsize=(5.7 * n, 14.5))
    gs = fig.add_gridspec(2, n, wspace=0.06, hspace=0.30, left=0.05, right=0.985, top=0.96, bottom=0.08)
    letters = iter("abcdefghij")
    for r, (region, name) in enumerate([("la_plata", "La Plata basin"), ("peru", "Peru")]):
        # the outermost ring is left blank, as in the maps: there the moisture leaves the domain
        diffs = {g: blank_ring(res.run_field(region, g) - res.published_on(region, g)) for g in res.resolutions}
        dlev = diff_levels(np.concatenate([d.ravel() for d in diffs.values()]))
        group = []
        for c, g in enumerate(res.resolutions):
            lat, lon = axes(g)
            ax, m = draw_map(fig, gs[r, c], lat, lon, g, diffs[g], cmc.vik, dlev, "both",
                             f"({next(letters)}) {name}, {g:g}° minus 0.25°", geoms[region], c == 0)
            group.append(ax)
        fig.canvas.draw()
        big = dlev[-1]
        colorbar(fig, group, m, [-big, -big / 2, 0, big / 2, big],
                 f"change in evaporation that precipitates over the region (mm yr$^{{-1}}$), {res.label}")
    save(fig, f"resolution_{res.period}_differences")


def colorbar(fig, group, mappable, ticks, text, h=0.012, gap=0.045):
    x0 = min(a.get_position().x0 for a in group)
    x1 = max(a.get_position().x1 for a in group)
    y0 = min(a.get_position().y0 for a in group)
    cax = fig.add_axes([x0 + 0.08 * (x1 - x0), y0 - gap, 0.84 * (x1 - x0), h])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_label(text, fontsize=13)
    cb.ax.tick_params(labelsize=12)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=110)
    plt.close(fig)
    print("written", OUT / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", default="2001-2018", choices=sorted(PERIODS))
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    res = Results(args.period, args.work)
    global EXT, OUT
    OUT = res.out
    EXT = inner_extent(max(res.resolutions))
    countries(res)
    for coarse in res.resolutions:
        maps(res, coarse)
    if len(res.resolutions) > 1:
        differences(res)


if __name__ == "__main__":
    main()
