"""Step 4: compare the cell runs at each resolution with the published 0.25 deg dataset.

A region's result is the sum of its cell runs (run_cells.py), each weighted by the share of the cell
covered by the region's receptor cells: tracking is linear in the tagged precipitation, and single
cells lose almost no tagged moisture inside the domain. For every region and grid, summed over the
years of the period (area-weighted; on coarse grids land counts by its land fraction):
  TES   evaporation from land inside the domain that precipitates on the region / tagged precipitation
  CIES  the same for the land of the region's own country (country regions only)
  f     all evaporation inside the domain, land and ocean / tagged precipitation
  b     losses on the outermost ring of cells, the boundary inflow / tagged precipitation (runs only)
  num   interior losses and gains, the numerical terms / tagged precipitation (runs only)
  r     correlation of the source field with the published one averaged to the same grid

Published reference: e_track of the yearly stores summed over the receptor cells of each region, cached
in {work}/reference/{period}.nc. For 2001-2018 its TES reproduces column (3) of Table 3a, which is
printed alongside as a check. Regions with cell runs missing are skipped, so a subset can be checked,
e.g. Uruguay after `run_cells.py --region uruguay`.

Outputs in {work}/results/{period}/ (or --results): metrics.csv, summary.md, fields_{res}.nc (source
fields per region, cells and published, for maps).

    python compare.py --period 2001-2018 --resolutions 1.5 1.0 0.5
    python compare.py --period 2001-2018 --resolutions 1.5 --regions uruguay
"""
import argparse
import functools
from pathlib import Path

import dask
import dask.array as da
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from common import (COUNTRIES, FACTORS, FINE_LAT, FINE_LON, PERIODS, PUB_LAT, REGIONS, WORK,
                    YEARLY_STORE, block_mean, cell_area, cell_list, published_years, res_name, slug,
                    to_fine)

# Table 3a of the revised manuscript, 2001-2018, % of precipitation:
# (2) WAM2layers v2, land inside our domain; (3) this dataset.
TABLE3A = {"argentina": (49.9, 44.6), "bolivia": (57.9, 55.6), "brazil": (33.6, 31.1),
           "chile": (3.3, 3.3), "colombia": (33.6, 33.6), "ecuador": (36.5, 42.4),
           "french_guiana": (4.4, 3.4), "guyana": (9.7, 7.9), "paraguay": (60.8, 58.4),
           "peru": (47.4, 49.9), "suriname": (7.6, 6.7), "uruguay": (54.7, 56.6),
           "venezuela": (20.9, 18.3)}
# The remainder as printed in Table 3a, computed before rounding (it can differ from (2) - (3) above).
REMAINDER3A = {"argentina": 5.3, "bolivia": 2.3, "brazil": 2.5, "chile": 0.0, "colombia": -0.1,
               "ecuador": -5.9, "french_guiana": 1.0, "guyana": 1.8, "paraguay": 2.4, "peru": -2.6,
               "suriname": 0.9, "uruguay": -1.9, "venezuela": 2.5}


@functools.lru_cache(maxsize=None)
def load_grid(work: Path, res: float) -> xr.Dataset:
    """Read a grid file once and close it (reopening an open file crashed the HDF5 library)."""
    with xr.open_dataset(work / "masks" / res_name(res) / "grid.nc") as ds:
        return ds.load()


def published_reference(work: Path, period: str, store_template: str, workers: int) -> xr.Dataset:
    """Source field and tagged precipitation of every region from the published yearly stores."""
    cache = work / "reference" / f"{period}.nc"
    if cache.exists():
        with xr.open_dataset(cache) as ds:
            return ds.load()
    first, last = PERIODS[period]["years"]
    fine = load_grid(work, 0.25)
    field = np.zeros((len(REGIONS), 301, 261))
    precip = np.zeros(len(REGIONS))
    dask.config.set(scheduler="threads", num_workers=workers)
    store = published_years(store_template, first, last)
    if store.sizes["time"] != last - first + 1:
        raise ValueError(f"{store_template} does not hold every year of {first}-{last}")
    tag_lat = store.tag_lat.values.astype(float)
    tag_lon = store.tag_lon.values.astype(float)
    rows = np.rint((FINE_LAT[0] - tag_lat) / 0.25).astype(int)
    cols = np.rint((tag_lon - FINE_LON[0]) / 0.25).astype(int)
    member = fine.region_mask.values[:, rows, cols] > 0.5                   # (region, receptor)
    receptor_area = cell_area(tag_lat, 0.25)
    e_track = store.e_track.data.astype("float64").sum(axis=0)              # (receptor, lat, lon)
    field += da.tensordot(member.astype("float64"), e_track, axes=([1], [0])).compute()
    tp = store.tagged_precip.values.astype("float64").sum(axis=0)
    precip += member @ (tp * receptor_area)
    print(f"published {first}-{last} read", flush=True)
    ref = xr.Dataset({"e_track": (("region", "latitude", "longitude"), field, {"units": "kg m-2"}),
                      "precip_kg": (("region",), precip, {"units": "kg"})},
                     coords={"region": REGIONS, "latitude": PUB_LAT, "longitude": np.arange(261) * 0.25 - 90.0},
                     attrs={"years": f"{first}-{last}", "source": store_template})
    cache.parent.mkdir(parents=True, exist_ok=True)
    ref.to_netcdf(cache)
    return ref


def run_sums(folder: Path, first: int, last: int):
    """Sum the daily WAM2layers output of one run over the years first..last."""
    days = pd.date_range(f"{first}-01-01", f"{last}-12-31", freq="D")
    files = [folder / f"backtrack_{d.strftime('%Y-%m-%d')}T00-00.nc" for d in days]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{folder}: {len(missing)} daily files missing, first {missing[:2]}")
    sums = {}
    for path in files:
        with netCDF4.Dataset(path) as nc:
            for var in ("e_track", "tagged_precip", "losses", "gains"):
                values = np.ma.filled(nc[var][0], 0.0).astype("float64")
                sums[var] = sums.get(var, 0.0) + values
    return sums


def markdown(df: pd.DataFrame, digits: int) -> str:
    """A pandas table as a Markdown table, without extra packages."""
    lines = ["| region | " + " | ".join(map(str, df.columns)) + " |", "|---" * (len(df.columns) + 1) + "|"]
    for name, row in df.iterrows():
        cells = ["" if pd.isna(v) else f"{v:.{digits}f}" for v in row]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def metrics(e_track, precip_kg, area, grid, region, losses=None, gains=None):
    out = {"P_km3": precip_kg / 1e12,
           "f": 100 * np.sum(e_track * area) / precip_kg,
           "TES": 100 * np.sum(e_track * grid.land_fraction.values * area) / precip_kg}
    if region in [slug(c) for c in COUNTRIES]:
        k = [slug(c) for c in COUNTRIES].index(region)
        out["CIES"] = 100 * np.sum(e_track * grid.country_land_fraction.values[k] * area) / precip_kg
    if losses is not None:
        ring = np.zeros(e_track.shape, bool)
        ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
        out["b"] = 100 * np.sum(losses * ring * area) / precip_kg
        out["num"] = 100 * (np.sum(losses * ~ring * area) + np.sum(gains * area)) / precip_kg
    return out


def cell_sums(work: Path, period: str, res: float, regions):
    """Region sums from the cell runs of run_cells.py over the years of the period.

    Returns the fields of e_track, losses and gains (region, latitude, longitude; kg m-2 of source
    cell), the tagged precipitation (region; kg), which regions lack cell runs, and the grid. Every
    cell is weighted by the share of its area covered by the region's receptor cells.
    """
    first, last = PERIODS[period]["years"]
    years = list(range(first, last + 1))
    grid = load_grid(work, res)
    rows, cols = cell_list(grid)
    area = grid.cell_area.values
    shares = grid.region_mask.sel(region=regions).values[:, rows, cols]            # (region, cell)
    folder = work / "cells" / period / res_name(res)
    shape = (len(regions), grid.latitude.size, grid.longitude.size)
    out = {var: np.zeros(shape) for var in ("e_track", "losses", "gains")}
    precip = np.zeros(len(regions))
    missing = np.zeros(len(regions), bool)
    for i in range(len(rows)):
        w = shares[:, i]
        if not w.any():
            continue
        path = folder / f"cell_{i:05d}.nc"
        if not path.exists():
            missing |= w > 0
            continue
        with xr.open_dataset(path) as ds:
            ds = ds.sel(year=years).load()
        for var in out:
            out[var] += w[:, None, None] * ds[var].values.sum(axis=0)[None]
        precip += w * float(ds.tagged_precip.values.sum()) * area[rows[i]]
    return out, precip, missing, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=sorted(PERIODS), required=True)
    parser.add_argument("--resolutions", type=float, nargs="+", required=True,
                        choices=[r for r in FACTORS if r != 0.25], help="grids with cell runs to compare")
    parser.add_argument("--regions", nargs="+", default=REGIONS, choices=REGIONS)
    parser.add_argument("--store", default=YEARLY_STORE,
                        help="published yearly sums: consolidated store, or one store per year with {year}")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--results", type=Path, help="output folder, default {work}/results/{period}")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out = args.results or args.work / "results" / args.period
    ref = published_reference(args.work, args.period, args.store, args.workers)
    fine = load_grid(args.work, 0.25)
    rows, fields = [], {}
    for region in args.regions:
        r = REGIONS.index(region)
        rows.append(dict(region=region, grid="0.25", source="published",
                         **metrics(to_fine(ref.e_track.values[r]), float(ref.precip_kg.values[r]),
                                   fine.cell_area.values[:, None], fine, region)))
    for res in sorted(args.resolutions):
        sums, precip, missing, grid = cell_sums(args.work, args.period, res, args.regions)
        area = grid.cell_area.values[:, None]
        for k, region in enumerate(args.regions):
            if missing[k]:
                print(f"{res_name(res)} {region}: cell runs missing, skipped", flush=True)
                continue
            r = REGIONS.index(region)
            row = dict(region=region, grid=f"{res:g}", source="cells",
                       **metrics(sums["e_track"][k], precip[k], area, grid, region,
                                 sums["losses"][k], sums["gains"][k]))
            pub = block_mean(to_fine(ref.e_track.values[r]), FACTORS[res], fine.cell_area.values)
            row["r"] = float(np.corrcoef(sums["e_track"][k].ravel(), pub.ravel())[0, 1])
            rows.append(row)
            fields.setdefault(res, {})[region] = (sums["e_track"][k] / precip[k],
                                                  pub / float(ref.precip_kg.values[r]))

    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    for res, per_region in fields.items():
        grid = load_grid(args.work, res)
        names = list(per_region)
        xr.Dataset({"run": (("region", "latitude", "longitude"), np.stack([per_region[n][0] for n in names])),
                    "published": (("region", "latitude", "longitude"),
                                  np.stack([per_region[n][1] for n in names]))},
                   coords={"region": names, "latitude": grid.latitude, "longitude": grid.longitude},
                   attrs={"units": "kg m-2 of source cell per kg of tagged precipitation",
                          "period": args.period}).to_netcdf(out / f"fields_{res_name(res)}.nc")

    # Markdown summary: one table per quantity, regions as rows, grids as columns
    coarse = sorted(fields, reverse=True)
    cols = ["0.25 published"] + [f"{res:g} cells" for res in coarse]
    lines = [f"# Resolution test, {args.period}", "",
             "Published: AguaTrack-ARCO-SA at 0.25 deg. Cells: WAM2layers v3.3.1 with the input block-averaged "
             "to the grid, every receptor cell tracked separately, regions summed by receptor share.",
             "num: tagged moisture lost inside the domain plus numerical gains, % of precipitation.",
             "r: correlation of the source map with the published one averaged to the same grid.", ""]
    for quantity in ("TES", "CIES", "f", "b", "num", "r"):
        pivot = table.assign(col=table["grid"] + " " + table["source"]).pivot(
            index="region", columns="col", values=quantity)
        pivot = pivot.reindex(index=[n for n in REGIONS if n in pivot.index],
                              columns=[c for c in cols if c in pivot.columns]).dropna(how="all")
        if pivot.empty:
            continue
        if quantity in ("TES", "CIES", "f"):
            for res in coarse:
                pivot[f"{res:g} - 0.25"] = pivot[f"{res:g} cells"] - pivot["0.25 published"]
        if quantity == "TES" and args.period == "2001-2018":
            pivot["Table 3a (3)"] = [TABLE3A.get(n, (np.nan, np.nan))[1] for n in pivot.index]
            pivot["Table 3a remainder"] = [REMAINDER3A.get(n, np.nan) for n in pivot.index]
        lines += [f"## {quantity}", "", markdown(pivot, 3 if quantity == "r" else 2), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
