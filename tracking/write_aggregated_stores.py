"""Write the monthly and yearly stores of the dataset from the daily stores.

Reads the daily stores written by write_daily_store.py, one per year, and writes the two stores of
AguaTrack-ARCO-SA-Aggregated:

    AguaTrack_ARCO_SA_monthly.zarr   e_track (month, tagging_mask, latitude, longitude), chunks (months, 10, 301, 261)
    AguaTrack_ARCO_SA_yearly.zarr    e_track (year, tagging_mask, latitude, longitude), chunks (years, 100, 301, 261)

Both also hold tagged_precip (time, tagging_mask) and lsm (latitude, longitude), which is true
exactly at the receptor cells. e_track is summed by the month or year of evaporation and
tagged_precip by the month or year of precipitation, which is what summing the daily time series
gives. gains and losses are not included. Compression: Blosc, zstd level 5, bit-shuffle.

    python write_aggregated_stores.py --daily stores/AguaTrack_ARCO_SA_daily --years 1990 2019 \
        --out stores/AguaTrack_ARCO_SA_Aggregated

Each chunk of the monthly store reads one chunk of every daily store, and the yearly sums are formed
in the same pass. A month or year without any daily value stays empty (NaN). For a test of a few
cells, --receptors writes only the chunks that hold those cells.
"""
import argparse
import warnings
from pathlib import Path

import dask.array as da
import numpy as np
import xarray as xr
import zarr
from zarr.codecs import BloscCodec

COMPRESSOR = BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")
RECEPTORS_PER_CHUNK = {"monthly": 10, "yearly": 100}
# The stores keep their metadata consolidated, as the published ones do; zarr warns that this is not
# yet part of the Zarr v3 specification.
warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")


def create_store(store: Path, template: xr.Dataset, times, per_chunk: int) -> None:
    """Write the coordinates, lsm and empty arrays of an aggregated store."""
    n_t, n_r = len(times), template.sizes["tagging_mask"]
    n_y, n_x = template.sizes["latitude"], template.sizes["longitude"]
    lsm = np.zeros((n_y, n_x), dtype=bool)
    iy = np.abs(template.latitude.values[:, None] - template.tag_lat.values[None, :]).argmin(0)
    ix = np.abs(template.longitude.values[:, None] - template.tag_lon.values[None, :]).argmin(0)
    lsm[iy, ix] = True
    chunks = (n_t, per_chunk, n_y, n_x)
    ds = xr.Dataset(
        {"e_track": (("time", "tagging_mask", "latitude", "longitude"),
                     da.full((n_t, n_r, n_y, n_x), np.nan, dtype="float32", chunks=chunks),
                     template.e_track.attrs),
         "tagged_precip": (("time", "tagging_mask"),
                           da.full((n_t, n_r), np.nan, dtype="float32", chunks=(n_t, n_r)),
                           template.tagged_precip.attrs),
         "lsm": (("latitude", "longitude"), lsm)},
        coords={"time": times, "tagging_mask": template.tagging_mask.values,
                "tag_lat": template.tag_lat, "tag_lon": template.tag_lon,
                "latitude": template.latitude, "longitude": template.longitude})
    encoding = {"e_track": {"chunks": chunks, "compressors": [COMPRESSOR]},
                "tagged_precip": {"chunks": (n_t, n_r), "compressors": [COMPRESSOR]},
                "lsm": {"compressors": [COMPRESSOR]}}
    ds.to_zarr(store, mode="w", zarr_format=3, encoding=encoding, compute=False, consolidated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--daily", type=Path, required=True, help="folder with the daily stores YYYY.zarr")
    parser.add_argument("--years", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    parser.add_argument("--out", type=Path, required=True, help="folder for the two aggregated stores")
    parser.add_argument("--receptors", type=int, nargs="+",
                        help="write only the chunks that hold these tagging_mask indices")
    args = parser.parse_args()

    years = list(range(args.years[0], args.years[1] + 1))
    daily = {y: xr.open_zarr(args.daily / f"{y}.zarr") for y in years}
    template = daily[years[0]]
    n_r = template.sizes["tagging_mask"]
    months = xr.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-01", freq="MS")
    starts = xr.date_range(f"{years[0]}-01-01", f"{years[-1]}-01-01", freq="YS")
    monthly_store = args.out / "AguaTrack_ARCO_SA_monthly.zarr"
    yearly_store = args.out / "AguaTrack_ARCO_SA_yearly.zarr"
    create_store(monthly_store, template, months, RECEPTORS_PER_CHUNK["monthly"])
    create_store(yearly_store, template, starts, RECEPTORS_PER_CHUNK["yearly"])
    monthly, yearly = zarr.open_group(monthly_store, mode="r+"), zarr.open_group(yearly_store, mode="r+")

    # tagged_precip: small, summed in one go
    precip = xr.concat([daily[y].tagged_precip.load() for y in years], dim="time")
    by_month = precip.resample(time="MS").sum(min_count=1)
    monthly["tagged_precip"][:] = by_month.values
    yearly["tagged_precip"][:] = by_month.resample(time="YS").sum(min_count=1).values

    # e_track: one chunk of the yearly store (100 receptors) at a time, built from ten chunks of the
    # monthly store (10 receptors each), each of which reads one chunk of every daily store.
    # About 3.5 GB of memory.
    n_y, n_x = template.sizes["latitude"], template.sizes["longitude"]
    step_y, step_m = RECEPTORS_PER_CHUNK["yearly"], RECEPTORS_PER_CHUNK["monthly"]
    starts_y = (sorted({r // step_y * step_y for r in args.receptors}) if args.receptors
                else range(0, n_r, step_y))
    for start_y in starts_y:
        stop_y = min(start_y + step_y, n_r)
        by_year = np.full((len(years), stop_y - start_y, n_y, n_x), np.nan, dtype="float32")
        for start_m in range(start_y, stop_y, step_m):
            part = slice(start_m, min(start_m + step_m, stop_y))
            by_month = np.full((len(months), part.stop - part.start, n_y, n_x), np.nan, dtype="float32")
            for i, y in enumerate(years):
                days = daily[y].e_track.isel(tagging_mask=part).load()
                months_of_year = days.resample(time="MS").sum(min_count=1).values
                by_month[12 * i:12 * i + 12] = months_of_year
                year_sum = np.nansum(months_of_year, axis=0)
                year_sum[np.isnan(months_of_year).all(axis=0)] = np.nan
                by_year[i, part.start - start_y:part.stop - start_y] = year_sum
            monthly["e_track"][:, part] = by_month
        yearly["e_track"][:, start_y:stop_y] = by_year
        print(f"{stop_y} of {n_r} receptors", flush=True)
    zarr.consolidate_metadata(monthly_store)
    zarr.consolidate_metadata(yearly_store)
    print(f"written {monthly_store} and {yearly_store}")


if __name__ == "__main__":
    main()
