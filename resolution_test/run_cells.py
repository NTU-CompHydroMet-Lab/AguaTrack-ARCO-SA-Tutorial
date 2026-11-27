"""Step 3: track every receptor cell of a grid separately with WAM2layers, one run per cell.

As in the published dataset, each land cell that holds receptors is tagged on its own: on the coarse
grids, every cell that the 0.25 deg receptor cells cover, wholly or in part (804 cells at 1.5 deg,
1,711 at 1 deg, 6,527 at 0.5 deg). Each run is plain upstream WAM2layers v3.3.1 on one CPU core,
`wam2layers track config.yaml`, with the settings of the published dataset (common.WAM2LAYERS_SETTINGS)
and a tagging mask that is 1 on the cell and 0 elsewhere. Tracking is linear in the tagged
precipitation, so a region's sources are the sum of its cells (compare.py).

For every cell the script
  1. writes the mask and the configuration into {work}/runs/{period}/{res}/cell_NNNNN/,
  2. runs `wam2layers track`, with its console output in {work}/logs/cells/{period}/{res}/cell_NNNNN.log,
  3. sums the daily output over each calendar year of the period and writes the sums to
     {work}/cells/{period}/{res}/cell_NNNNN.nc: e_track, losses and gains (year, latitude, longitude)
     and the tagged precipitation on the cell (year), all in kg m-2,
  4. deletes the daily output, unless --keep-daily is given.
Cells with a sums file are skipped, so the script can be stopped, rerun, or split over machines.

Cost on one CPU core, measured for a 1.5 deg cell: about 107 s per month tracked, so about 25 min per
cell for 2010 and 6.5 h for 2001-2018; a cell takes about 2.25 times as long at 1 deg and 9 times as
long at 0.5 deg. The whole 2001-2018 test is about 5,000 core-hours at 1.5 deg, 25,000 at 1 deg and
380,000 at 0.5 deg. Use --region to run only the cells of one region, which is enough to check a
result of the paper: the 16 cells of Uruguay at 1.5 deg take about 6 h on 16 cores.

    python run_cells.py --period 2010 --resolution 1.5 --region uruguay --jobs 16
    python run_cells.py --period 2001-2018 --resolution 1.5 --jobs 48
    python run_cells.py --period 2001-2018 --resolution 1.5 --cells 0 1 2 --keep-daily
"""
import argparse
import multiprocessing
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from common import BBOX, FACTORS, PERIODS, REGIONS, WAM2LAYERS_SETTINGS, WORK, axes, cell_list, res_name
from compare import load_grid, run_sums

SINGLE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                         "NUMEXPR_NUM_THREADS")}


def cell_config(work: Path, period: str, res: float, folder: Path) -> dict:
    """WAM2layers configuration of one cell run: the published settings, this grid and this period."""
    p = PERIODS[period]
    config = dict(WAM2LAYERS_SETTINGS)
    config.update(
        filename_template="not_used/{year}-{month:02d}-{day:02d}_fluxes_storages.nc",
        preprocessed_data_folder=str(work / "input" / res_name(res)),
        output_folder=str(folder / "output"),
        tracking_domain=list(BBOX),
        tagging_region=str(folder / "mask.nc"),
        # required by the configuration schema but not used for tracking
        preprocess_start_date=p["tracking_start_date"],
        preprocess_end_date=p["tracking_end_date"],
        tracking_start_date=p["tracking_start_date"],
        tracking_end_date=p["tracking_end_date"],
        tagging_start_date=p["tagging_start_date"],
        tagging_end_date=p["tagging_end_date"],
    )
    return config


def run_cell(index: int, row: int, col: int, work: Path, period: str, res: float, executable: str,
             keep_daily: bool) -> tuple[int, float, str]:
    target = work / "cells" / period / res_name(res) / f"cell_{index:05d}.nc"
    if target.exists():
        return index, 0.0, "skipped"
    start = time.time()
    lat, lon = axes(res)
    folder = work / "runs" / period / res_name(res) / f"cell_{index:05d}"
    if folder.exists():
        shutil.rmtree(folder)          # left over from an interrupted run
    (folder / "output").mkdir(parents=True)
    mask = np.zeros((lat.size, lon.size), "float32")
    mask[row, col] = 1.0
    xr.DataArray(mask, dims=("latitude", "longitude"), coords={"latitude": lat, "longitude": lon},
                 name="tagging_mask").to_netcdf(folder / "mask.nc")
    config_path = folder / "config.yaml"
    config_path.write_text(yaml.safe_dump(cell_config(work, period, res, folder), sort_keys=False))

    log_path = work / "logs" / "cells" / period / res_name(res) / f"cell_{index:05d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        result = subprocess.run([executable, "track", str(config_path)], stdout=log,
                                stderr=subprocess.STDOUT, env={**os.environ, **SINGLE_THREAD})
    if result.returncode:
        return index, time.time() - start, f"FAILED (exit {result.returncode}); see {log_path}"

    first, last = PERIODS[period]["years"]
    years = list(range(first, last + 1))
    yearly = [run_sums(folder / "output", y, y) for y in years]
    sums = xr.Dataset(
        {var: (("year", "latitude", "longitude"), np.stack([s[var] for s in yearly]), {"units": "kg m-2"})
         for var in ("e_track", "losses", "gains")},
        coords={"year": years, "latitude": lat, "longitude": lon})
    sums["tagged_precip"] = (("year",), np.array([s["tagged_precip"][row, col] for s in yearly]),
                             {"units": "kg m-2", "long_name": "tagged precipitation on the cell"})
    sums.attrs = {"period": period, "grid": f"{res} deg", "cell": index, "row": row, "col": col,
                  "cell_latitude": float(lat[row]), "cell_longitude": float(lon[col]),
                  "source": "sums over each calendar year of the daily output of `wam2layers track`"}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    sums.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4} for v in sums.data_vars})
    os.replace(tmp, target)
    if not keep_daily:
        shutil.rmtree(folder)
    return index, time.time() - start, "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=sorted(PERIODS), required=True)
    parser.add_argument("--resolution", type=float, required=True, choices=[r for r in FACTORS if r != 0.25])
    parser.add_argument("--region", choices=REGIONS, default="all_receptors",
                        help="run only the cells that hold receptors of this region")
    parser.add_argument("--cells", type=int, nargs="+", help="run only these cell numbers")
    parser.add_argument("--jobs", type=int, default=8, help="runs at the same time, one core each")
    parser.add_argument("--wam2layers", default="wam2layers", help="the wam2layers command")
    parser.add_argument("--keep-daily", action="store_true", help="keep the daily output of every run")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()

    grid = load_grid(args.work, args.resolution)
    rows, cols = cell_list(grid)
    share = grid.region_mask.sel(region=args.region).values[rows, cols]
    todo = [i for i in range(len(rows)) if share[i] > 0]
    if args.cells:
        todo = [i for i in todo if i in set(args.cells)]
    print(f"{res_name(args.resolution)}: {len(rows)} cells hold receptors; running {len(todo)} "
          f"({args.region}), {args.jobs} at a time", flush=True)

    failed = []
    # One process per run: the NetCDF library cannot be used from several threads at once.
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_cell, i, int(rows[i]), int(cols[i]), args.work, args.period,
                               args.resolution, args.wam2layers, args.keep_daily) for i in todo]
        for future in as_completed(futures):
            index, seconds, status = future.result()
            if status.startswith("FAILED"):
                failed.append(index)
            print(f"cell {index:05d}: {status}" + (f" in {seconds / 60:.1f} min" if seconds else ""), flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} cells failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
