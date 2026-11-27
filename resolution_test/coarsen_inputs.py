"""Step 1: cut the WAM2layers-preprocessed ERA5 input to the test domain and coarsen it.

Reads the 0.25 deg daily files {input}/{date}_fluxes_storages.nc (hourly, written by `wam2layers
preprocess`; a {year}/ subfolder per year also works) and writes, for every day and grid, {work}/input/{res}/{date}_fluxes_storages.nc
in the same format, so that `wam2layers track` reads them unchanged:

  - storages (s_upper, s_lower), evaporation and precipitation are given per unit area: area-weighted
    block means, which keep their totals over each coarse cell;
  - the layer fluxes (fx_*, fy_*) are given per metre of cell edge: plain block means, which keep the
    moisture crossing the edges of each coarse cell close to its 0.25 deg value.

The 0.25 deg grid is the cut alone, values unchanged. Days already written are skipped, so the script
can be stopped and rerun. Each file is written under a temporary name and renamed when complete, so two
machines can share the work: one going forward in time, the other with --reverse.

Examples:
    python coarsen_inputs.py --period 2010 --workers 16
    python coarsen_inputs.py --period 2001-2018 --resolutions 0.5 1.0 1.5 --workers 24
    python coarsen_inputs.py --period 2010 --limit 4          # first four days, to time the reading
"""
import argparse
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from common import (FACTORS, FINE_LAT, FINE_LON, GLOBAL_INPUT, PERIODS, WORK, axes, block_mean,
                    cell_area, res_name)

AREA_WEIGHTED = ["s_upper", "s_lower", "evap", "precip"]
PLAIN = ["fx_upper", "fy_upper", "fx_lower", "fy_lower"]
INPUT_FILE_GB = 0.535  # size of one global daily file, for the progress report


def input_file(src_root: Path, day: str) -> Path:
    """The preprocessed file of one day: {date}_fluxes_storages.nc, directly in src_root or in a {year}/ subfolder."""
    flat = src_root / f"{day}_fluxes_storages.nc"
    return flat if flat.exists() else src_root / day[:4] / f"{day}_fluxes_storages.nc"


def coarsen_day(day: str, src_root: Path, out_root: Path, resolutions) -> tuple[str, float, str]:
    targets = {res: out_root / res_name(res) / f"{day}_fluxes_storages.nc" for res in resolutions}
    todo = {res: path for res, path in targets.items() if not path.exists()}
    if not todo:
        return day, 0.0, "skipped"
    t0 = time.time()

    src = input_file(src_root, day)
    with xr.open_dataset(src) as ds:
        cut = ds.sel(latitude=slice(float(FINE_LAT[0]), float(FINE_LAT[-1])),
                     longitude=slice(float(FINE_LON[0]), float(FINE_LON[-1]))).load()
        time_encoding = {k: ds.time.encoding[k] for k in ("units", "calendar") if k in ds.time.encoding}
        global_attrs = dict(ds.attrs)
    if cut.sizes["latitude"] != 300 or cut.sizes["longitude"] != 264:
        raise ValueError(f"{src}: unexpected cut size {dict(cut.sizes)}; the input must cover 14.75 N to "
                         "60 S and 90.75 W to 25 W, i.e. the published domain and three more columns in the west")
    if not (np.allclose(cut.latitude, FINE_LAT) and np.allclose(cut.longitude, FINE_LON)):
        raise ValueError(f"{src}: grid points differ from the test grid")
    if cut.sizes["time"] != 24:
        raise ValueError(f"{src}: expected 24 hourly time steps, found {cut.sizes['time']}")

    weights = cell_area(FINE_LAT, 0.25)
    for res, path in todo.items():
        k = FACTORS[res]
        if k == 1:
            out = cut
        else:
            lat, lon = axes(res)
            data = {}
            for var in AREA_WEIGHTED + PLAIN:
                values = cut[var].values.astype("float64")
                mean = block_mean(values, k, weights if var in AREA_WEIGHTED else None)
                data[var] = (("time", "latitude", "longitude"), mean.astype("float32"), cut[var].attrs)
            out = xr.Dataset(
                data,
                coords={"time": cut.time.values,
                        "latitude": ("latitude", lat, cut.latitude.attrs),
                        "longitude": ("longitude", lon, cut.longitude.attrs)})
            out["latitude_bnds"] = (("latitude", "bnds"),
                                    np.stack([lat + res / 2, lat - res / 2], axis=1).astype("float32"),
                                    cut.latitude_bnds.attrs)
            out["longitude_bnds"] = (("longitude", "bnds"),
                                     np.stack([lon - res / 2, lon + res / 2], axis=1).astype("float32"),
                                     cut.longitude_bnds.attrs)
        out.attrs = dict(global_attrs)
        out.attrs["history"] = (
            f"{global_attrs.get('history', '')}; cut to 14.875 N - 60.125 S, 90.875 W - 24.875 W"
            + ("" if k == 1 else f" and block-averaged to {res} deg ({k} x {k} cells): area-weighted for "
               "storages, evaporation and precipitation, plain for layer fluxes")
            + " (AguaTrack-ARCO-SA resolution test)")

        for variable in out.variables.values():
            variable.encoding = {}  # drop the encoding of the global source files (chunk sizes etc.)
        compression = dict(zlib=True, complevel=1, shuffle=True)
        encoding = {var: dict(compression, dtype="float32",
                              chunksizes=(1, out.sizes["latitude"], out.sizes["longitude"]))
                    for var in AREA_WEIGHTED + PLAIN}
        encoding["time"] = dict(time_encoding, dtype="int64")
        path.parent.mkdir(parents=True, exist_ok=True)
        # unique per process, so two machines working on the same folder never share a temporary file
        tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.part")
        out.to_netcdf(tmp, encoding=encoding)
        os.replace(tmp, path)
    return day, time.time() - t0, "written"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=sorted(PERIODS), required=True)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[0.25, 0.5, 1.0, 1.5],
                        choices=sorted(FACTORS))
    parser.add_argument("--input", type=Path, default=GLOBAL_INPUT, help="global preprocessed input")
    parser.add_argument("--work", type=Path, default=WORK, help="working folder of the test")
    parser.add_argument("--workers", type=int, default=8, help="days processed at the same time")
    parser.add_argument("--limit", type=int, default=None, help="only the first N days")
    parser.add_argument("--reverse", action="store_true",
                        help="newest day first, e.g. for a second machine working from the other end")
    args = parser.parse_args()

    first, last = PERIODS[args.period]["input_days"]
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(first, last, freq="D")]
    if args.reverse:
        days = days[::-1]
    if args.limit:
        days = days[: args.limit]
    missing = [d for d in days if not input_file(args.input, d).exists()]
    if missing:
        sys.exit(f"{len(missing)} input days missing, first {missing[:3]}")

    out_root = args.work / "input"
    print(f"{len(days)} days {days[0]} to {days[-1]}, grids {[res_name(r) for r in args.resolutions]}, "
          f"{args.workers} workers, output {out_root}", flush=True)
    start, done, failed = time.time(), 0, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(coarsen_day, d, args.input, out_root, args.resolutions): d for d in days}
        for future in as_completed(futures):
            day = futures[future]
            try:
                _, seconds, status = future.result()
            except Exception as err:  # keep going; report at the end
                failed.append(day)
                print(f"FAILED {day}: {err!r}", flush=True)
                continue
            done += 1
            if status == "written" and (done % 20 == 0 or done == len(days)):
                hours = (time.time() - start) / 3600
                print(f"{done}/{len(days)} days, {hours * 60:.1f} min, "
                      f"about {done * INPUT_FILE_GB / max(hours, 1e-9):.0f} GB of input read per hour",
                      flush=True)
    print(f"finished: {done} days in {(time.time() - start) / 60:.1f} min, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(f"failed days: {sorted(failed)}")


if __name__ == "__main__":
    main()
