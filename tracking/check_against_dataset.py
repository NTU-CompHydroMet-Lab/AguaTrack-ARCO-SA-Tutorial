"""Compare a rerun of one receptor cell (run_receptors.py) with the published daily dataset.

Reads the daily output of the rerun, {output_folder}/receptor_N/daily/backtrack_*.nc, and the same
receptor and days from the published daily stores on Hugging Face (or a local copy, --root), and
reports for e_track, losses, gains and tagged_precip how far apart they are. Leave out the warm-up
month at the start of the backward integration (the last month of the run): it is not in the dataset.

    python check_against_dataset.py --receptor 6050 --start 2019-12-01 --end 2019-12-31

Columns of the report, per variable, over all days and grid cells of the period:
    published    sum of the published values (kg m-2 summed over cells and days)
    rerun        sum of the rerun values
    max |diff|   largest absolute difference in one cell on one day (kg m-2)
    rel. max     max |diff| divided by the largest published value
    r            correlation of the two over all cells and days
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

HERE = Path(__file__).resolve().parent
DAILY = "hf://datasets/AguaTrack/AguaTrack-ARCO-SA/AguaTrack_ARCO_SA_daily"
FIELDS = ("e_track", "losses", "gains")


def published(root: str, receptor: int, days: pd.DatetimeIndex) -> xr.Dataset:
    """The published daily values of one receptor cell on the given days, read from the yearly stores."""
    parts = []
    for year in sorted(set(days.year)):
        ds = xr.open_zarr(f"{root}/{year}.zarr")
        sel = ds[list(FIELDS) + ["tagged_precip"]].isel(tagging_mask=receptor)
        parts.append(sel.sel(time=days[days.year == year]).load())
    return xr.concat(parts, dim="time")


def rerun(folder: Path, days: pd.DatetimeIndex, lat: float, lon: float) -> xr.Dataset:
    """The daily output of the rerun on the given days; tagged_precip is the value on the receptor cell."""
    parts = []
    for day in days:
        path = folder / f"backtrack_{day:%Y-%m-%d}T00-00.nc"
        if not path.exists():
            raise SystemExit(f"missing: {path}")
        with xr.open_dataset(path) as ds:
            ds = ds[list(FIELDS) + ["tagged_precip"]].load()
        ds["tagged_precip"] = ds.tagged_precip.sel(latitude=lat, longitude=lon, method="nearest")
        parts.append(ds.squeeze(drop=True).expand_dims(time=[day]))
    return xr.concat(parts, dim="time")


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype("float64").ravel(), b.astype("float64").ravel()
    diff = np.abs(b - a)
    top = np.abs(a).max()
    r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
    return {"published": a.sum(), "rerun": b.sum(), "max |diff|": diff.max(),
            "rel. max": diff.max() / top if top > 0 else np.nan, "r": r}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--receptor", type=int, required=True, help="tagging_mask index")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml",
                        help="the configuration given to run_receptors.py, to find the output")
    parser.add_argument("--root", default=DAILY, help="the daily stores: Hugging Face or a local copy")
    args = parser.parse_args()

    base = yaml.safe_load(args.config.read_text())
    folder = (args.config.parent / base["output_folder"]).resolve() / f"receptor_{args.receptor:05d}"
    run_config = yaml.safe_load((folder / "config.yaml").read_text())
    west, south, east, north = run_config["tagging_region"]
    lat, lon = (south + north) / 2, (west + east) / 2
    days = pd.date_range(args.start, args.end, freq="D")

    pub = published(args.root, args.receptor, days)
    tag_lat, tag_lon = float(pub.tag_lat), float(pub.tag_lon)
    if abs(tag_lat - lat) > 1e-3 or abs(tag_lon - lon) > 1e-3:
        raise SystemExit(f"receptor {args.receptor} is at {tag_lat}, {tag_lon} in the dataset "
                         f"but the rerun tagged {lat}, {lon}")
    new = rerun(folder / "daily", days, lat, lon)
    new = new.sel(latitude=pub.latitude.values, longitude=pub.longitude.values, method="nearest")
    for dim in ("latitude", "longitude"):
        if not np.allclose(new[dim].values, pub[dim].values, atol=1e-3):
            raise SystemExit(f"the {dim} of the rerun and of the dataset differ")

    rows = {v: compare(pub[v].values, new[v].values) for v in FIELDS + ("tagged_precip",)}
    table = pd.DataFrame(rows).T
    print(f"receptor {args.receptor} ({tag_lat:.2f}, {tag_lon:.2f}), {args.start} to {args.end}, "
          f"{len(days)} days\n")
    with pd.option_context("display.float_format", "{:.6g}".format):
        print(table.to_string())
    out = folder / f"check_{args.start}_{args.end}.csv"
    table.to_csv(out)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
