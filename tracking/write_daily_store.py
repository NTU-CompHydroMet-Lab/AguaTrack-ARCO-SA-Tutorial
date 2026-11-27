"""Write one year of the tracking output of run_receptors.py to a daily Zarr store of the dataset.

Reads the daily WAM2layers output of every receptor cell, {output_folder}/receptor_N/daily/
backtrack_YYYY-MM-DDT00-00.nc, and writes the year to one Zarr v3 store with the layout of the
published daily stores (AguaTrack_ARCO_SA_daily/YYYY.zarr):

    e_track, gains, losses  (time, tagging_mask, latitude, longitude)  float32
                            chunks (days of the year, 10, 301, 261)
    tagged_precip           (time, tagging_mask)                       float32, one chunk
    tagging_mask, tag_lat, tag_lon from receptors.csv; latitude, longitude from the output
    compression             Blosc, zstd level 5, bit-shuffle

tagged_precip is the tagged precipitation on the receptor cell. Each chunk holds ten neighbouring
receptors and is written as a whole, so --jobs processes can write different chunks at the same
time; each needs about 3.5 GB of memory.

    python write_daily_store.py --year 2019 --store stores/AguaTrack_ARCO_SA_daily/2019.zarr --jobs 8

With --allow-missing, receptors or days without output are left empty (NaN). For a test run of a few
cells, --receptors writes only the chunks that hold those cells:

    python write_daily_store.py --year 2019 --store test/2019.zarr --receptors 6050 17283 --allow-missing
"""
import argparse
import csv
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
import yaml
import zarr
from zarr.codecs import BloscCodec

HERE = Path(__file__).resolve().parent
FIELDS = ("e_track", "gains", "losses")
RECEPTORS_PER_CHUNK = 10
COMPRESSOR = BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")
# The stores keep their metadata consolidated, as the published ones do; zarr warns that this is not
# yet part of the Zarr v3 specification.
warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")


def read_receptors(path: Path) -> pd.DataFrame:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return pd.DataFrame({"tagging_mask": np.array([int(r["tagging_mask"]) for r in rows], "int32"),
                         "tag_lat": np.array([float(r["tag_lat"]) for r in rows], "float32"),
                         "tag_lon": np.array([float(r["tag_lon"]) for r in rows], "float32")})


def output_file(output: Path, receptor: int, day: pd.Timestamp) -> Path:
    return output / f"receptor_{receptor:05d}" / "daily" / f"backtrack_{day:%Y-%m-%d}T00-00.nc"


def create_store(store: Path, days: pd.DatetimeIndex, receptors: pd.DataFrame, example: Path,
                 config: dict) -> None:
    """Write the coordinates, attributes and empty arrays of the store."""
    with xr.open_dataset(example) as ds:
        lat, lon = ds.latitude.values, ds.longitude.values
        var_attrs = {v: dict(ds[v].attrs) for v in FIELDS + ("tagged_precip",)}
        attrs = {k: v for k, v in ds.attrs.items() if k != "WAM2Layers_config"}
    attrs["WAM2Layers_config"] = json.dumps(config)
    n_t, n_r = len(days), len(receptors)
    field_chunks = (n_t, RECEPTORS_PER_CHUNK, len(lat), len(lon))
    data = {v: (("time", "tagging_mask", "latitude", "longitude"),
                da.full((n_t, n_r, len(lat), len(lon)), np.nan, dtype="float32", chunks=field_chunks),
                var_attrs[v]) for v in FIELDS}
    data["tagged_precip"] = (("time", "tagging_mask"),
                             da.full((n_t, n_r), np.nan, dtype="float32", chunks=(n_t, n_r)),
                             var_attrs["tagged_precip"])
    ds = xr.Dataset(data, coords={"time": days,
                                  "tagging_mask": receptors.tagging_mask.values,
                                  "tag_lat": ("tagging_mask", receptors.tag_lat.values),
                                  "tag_lon": ("tagging_mask", receptors.tag_lon.values),
                                  "latitude": lat, "longitude": lon}, attrs=attrs)
    encoding = {v: {"chunks": field_chunks, "compressors": [COMPRESSOR]} for v in FIELDS}
    encoding["tagged_precip"] = {"chunks": (n_t, n_r), "compressors": [COMPRESSOR]}
    encoding["time"] = {"units": "seconds since 1900-01-01", "calendar": "standard", "dtype": "int64"}
    ds.to_zarr(store, mode="w", zarr_format=3, encoding=encoding, compute=False, consolidated=False)


def write_chunk(store: Path, output: Path, days: pd.DatetimeIndex, start: int,
                receptors: list[int], positions: list[tuple[float, float]],
                allow_missing: bool) -> tuple[int, np.ndarray, int]:
    """Read ten receptors for the whole year and write them as one chunk of each field."""
    shape = None
    fields = {}
    precip = np.full((len(days), len(receptors)), np.nan, dtype="float32")
    missing = 0
    for j, (receptor, (lat, lon)) in enumerate(zip(receptors, positions)):
        for t, day in enumerate(days):
            path = output_file(output, receptor, day)
            if not path.exists():
                if not allow_missing:
                    raise FileNotFoundError(path)
                missing += 1
                continue
            with xr.open_dataset(path) as ds:
                if shape is None:
                    shape = (len(days), len(receptors), ds.sizes["latitude"], ds.sizes["longitude"])
                    fields = {v: np.full(shape, np.nan, dtype="float32") for v in FIELDS}
                for v in FIELDS:
                    fields[v][t, j] = ds[v].isel(time=0).values
                precip[t, j] = ds.tagged_precip.isel(time=0).sel(latitude=lat, longitude=lon,
                                                                 method="nearest").values
    if fields:   # a chunk without any output is not written and stays empty
        group = zarr.open_group(store, mode="r+")
        for v in FIELDS:
            group[v][:, start:start + len(receptors)] = fields[v]
    return start, precip, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--store", type=Path, required=True, help="the Zarr store to write, e.g. 2019.zarr")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml",
                        help="the configuration given to run_receptors.py, to find the output")
    parser.add_argument("--list", type=Path, default=HERE / "receptors.csv",
                        help="receptor cells, columns tagging_mask, tag_lat, tag_lon")
    parser.add_argument("--jobs", type=int, default=1, help="chunks written at the same time")
    parser.add_argument("--allow-missing", action="store_true",
                        help="leave receptors and days without output empty instead of stopping")
    parser.add_argument("--receptors", type=int, nargs="+",
                        help="write only the chunks that hold these tagging_mask indices")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    output = (args.config.parent / config["output_folder"]).resolve()
    receptors = read_receptors(args.list)
    if not (receptors.tagging_mask.values == np.arange(len(receptors))).all():
        raise SystemExit(f"{args.list} must list the receptors in order, 0, 1, 2, ...")
    days = pd.date_range(f"{args.year}-01-01", f"{args.year}-12-31", freq="D")

    if args.receptors:
        starts = sorted({r // RECEPTORS_PER_CHUNK * RECEPTORS_PER_CHUNK for r in args.receptors})
    else:
        starts = range(0, len(receptors), RECEPTORS_PER_CHUNK)
    candidates = args.receptors or receptors.tagging_mask
    example = next((p for r in candidates for p in [output_file(output, int(r), days[-1])] if p.exists()),
                   None)
    if example is None:
        raise SystemExit(f"no output for {days[-1]:%Y-%m-%d} in {output}")
    create_store(args.store, days, receptors, example, config)

    precip = np.full((len(days), len(receptors)), np.nan, dtype="float32")
    missing = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = []
        for start in starts:
            part = receptors.iloc[start:start + RECEPTORS_PER_CHUNK]
            futures.append(pool.submit(write_chunk, args.store, output, days, start,
                                       [int(r) for r in part.tagging_mask],
                                       list(zip(part.tag_lat.astype(float), part.tag_lon.astype(float))),
                                       args.allow_missing))
        for k, future in enumerate(futures, 1):
            start, values, n_missing = future.result()
            precip[:, start:start + values.shape[1]] = values
            missing += n_missing
            if k % 100 == 0 or k == len(futures):
                print(f"{k} of {len(futures)} chunks", flush=True)

    group = zarr.open_group(args.store, mode="r+")
    group["tagged_precip"][:] = precip
    zarr.consolidate_metadata(args.store)
    print(f"written {args.store}" + (f"; {missing} receptor-days without output left empty" if missing else ""))


if __name__ == "__main__":
    main()
