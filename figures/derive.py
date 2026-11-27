"""Step 1: compute the small derived files behind Figs. 1, 2, A1, A3 and Tables 3 and 5.

What it makes, in figures/derived/:
  sources_by_region_yearly.nc   for every year and receptor, e_track summed over 15 source regions
                                (land of each of the 13 Table 3 countries, other land inside the
                                domain, ocean inside the domain), each source cell weighted by
                                cos(latitude); tagged_precip; and the source field of the La Plata
                                basin (e_track summed over its 5,175 receptors). About 100 MB.
  tracked_fraction_1990_2019.nc for every receptor, the 1990-2019 tracked fraction f and the share
                                of precipitation from land inside the domain (Figs. 1 and A1).
  enso_box_monthly.nc           the same 15 region sums and tagged_precip for every month and every
                                receptor of the central-south Chile box (117 receptors; Table 5, JJA).
A share of precipitation is a region sum divided by tagged_precip * cos(tag_lat), both summed over
the receptors and years wanted.

Inputs: the published yearly sums (one pass over all receptors) and monthly sums (the 22 chunks
that hold the Chile box), by default the consolidated stores on Hugging Face; HydroBASINS level 2
(../data/) for the La Plata basin; Natural Earth countries (downloaded by regionmask on first use).

Usage:
  python derive.py                                     # read from Hugging Face
  python derive.py --yearly /data/yearly/{year}_yearly_sum.zarr --monthly /data/monthly/{year}_monthly_sum.zarr
  python derive.py --dry-run                           # open the stores, print what would be read, stop
  python derive.py --part yearly                       # only the yearly part (or --part monthly)
Options --workers (dask threads, default 8) and --out (default figures/derived).

Cost:
  yearly part:  all 252 chunks of e_track, 96.2 GB compressed on Hugging Face, 237 GB decompressed.
                From Hugging Face the time is set by the connection: about 16 minutes at 100 MB/s,
                80 minutes at 20 MB/s. From a local copy (one store per year on a network disk,
                16 threads): 7 minutes.
  monthly part: 22 chunks, 4.0 GB compressed, 25 GB decompressed; 1.3 minutes from a local copy.
  Opening the stores and building the masks: 1 to 2 minutes.
  Memory: about 2.5 GB per thread with the chunks of the Hugging Face stores (30 years x 100
  receptors, 0.9 GB each), so the default 8 threads need about 20 GB; use --workers 4 for 10 GB.
  With one store per year (10 receptors a chunk), 16 threads needed 3 GB.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # parallel over chunks (dask threads), not inside each product

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

GB = 1e9


def region_sums(block, W):
    """One chunk of e_track (time, receptor, lat, lon) -> sums over the source regions (time, receptor, region)."""
    nt, nr = block.shape[:2]
    out = np.empty((nt, nr, W.shape[1]))
    for t in range(nt):                   # one time step at a time keeps the float64 copy small
        out[t] = block[t].reshape(nr, -1) @ W
    return out


def by_region(e, W):
    """Lazy region sums of a dask array e (time, receptor, lat, lon), one task per chunk."""
    return da.map_blocks(partial(region_sums, W=W), e, dtype="float64", drop_axis=[2, 3], new_axis=2,
                         chunks=e.chunks[:2] + ((W.shape[1],),))


def source_masks(lsm):
    """Country of every land source cell (0 for ocean and for land outside the 13 countries)."""
    lon2, lat2 = np.meshgrid(C.LON, C.LAT)
    src = C.country_of_points(lat2, lon2)
    src[~lsm] = 0
    return src


def compute(arrays, workers):
    t0 = time.time()
    with ProgressBar(minimum=5, dt=10):
        out = dask.compute(*arrays, scheduler="threads", num_workers=workers)
    return out, time.time() - t0


def yearly_part(args, enc):
    ds = C.open_store(args.yearly)
    years = ds.time.dt.year.values
    e = ds.e_track.data
    print(f"yearly store {args.yearly}: {len(years)} years, {e.npartitions} chunks of e_track, "
          f"{e.nbytes / GB:.0f} GB decompressed", flush=True)
    lsm = ds.lsm.values.astype(bool)
    src = source_masks(lsm)
    tag_lat = ds.tag_lat.values.astype(float)
    tag_lon = ds.tag_lon.values.astype(float)
    rec = C.country_of_points(tag_lat, tag_lon)
    in_lp = C.laplata_mask(tag_lat, tag_lon, args.hybas)
    print(f"  receptors {len(tag_lat)}, of which {in_lp.sum()} in the La Plata basin and "
          f"{(rec > 0).sum()} in the 13 countries", flush=True)
    tp = ds.tagged_precip.values.astype(np.float64)
    if args.dry_run:
        return lsm, src, tag_lat, tag_lon

    W = C.region_weights(lsm, src)
    lp_sum = e[:, np.flatnonzero(in_lp)].sum(axis=1, dtype="float64")     # La Plata source field
    (regions, lp_field), secs = compute([by_region(e, W), lp_sum], args.workers)
    print(f"  yearly pass done in {secs / 60:.1f} min", flush=True)

    region_attrs = dict(long_name="e_track summed over the source cells of each region, each cell weighted by "
                                  "cos(latitude)", units="mm (cos-latitude-weighted sum)",
                        note="divide by tagged_precip * cos(tag_lat) for a share of precipitation")
    out = xr.Dataset(
        {"e_track_by_region": (("year", "receptor", "region"), regions, region_attrs),
         "tagged_precip": (("year", "receptor"), tp, dict(long_name="tagged precipitation", units="mm")),
         "laplata_e_track": (("year", "latitude", "longitude"), lp_field,
                             dict(long_name="e_track summed over the receptors of the La Plata basin (no weights)",
                                  units="mm")),
         "lsm": (("latitude", "longitude"), lsm.astype(np.int8), dict(long_name="land-sea mask of the dataset")),
         "source_country": (("latitude", "longitude"), src,
                            dict(long_name="country of each land source cell", note="0 none, k = region k - 1"))},
        coords={"year": years, "receptor": ds.tagging_mask.values, "region": C.REGIONS,
                "latitude": C.LAT, "longitude": C.LON,
                "tag_lat": ("receptor", tag_lat), "tag_lon": ("receptor", tag_lon),
                "receptor_country": ("receptor", rec, dict(note="0 none, k = region k - 1")),
                "in_laplata": ("receptor", in_lp.astype(np.int8),
                               dict(note="HydroBASINS level 2, Pfafstetter 64"))},
        attrs=dict(source=str(args.yearly), history="figures/derive.py"))
    path = args.out / "sources_by_region_yearly.nc"
    out.to_netcdf(path, encoding={k: enc for k in ("e_track_by_region", "tagged_precip", "laplata_e_track")})
    print(f"written {path} ({path.stat().st_size / 1e6:.0f} MB)")

    den = (tp * np.cos(np.deg2rad(tag_lat))).sum(axis=0)
    tf = xr.Dataset(
        {"tracked_fraction": ("receptor", 100 * regions.sum(axis=2).sum(axis=0) / den,
                              dict(long_name="tracked fraction f, 1990-2019", units="%")),
         "land_share": ("receptor", 100 * regions[:, :, :C.OCEAN].sum(axis=2).sum(axis=0) / den,
                        dict(long_name="share of precipitation from land inside the domain, 1990-2019 "
                                       "(precipitation recycling ratio)", units="%"))},
        coords={"receptor": ds.tagging_mask.values, "tag_lat": ("receptor", tag_lat), "tag_lon": ("receptor", tag_lon)},
        attrs=dict(note="area-weighted 30-year sums; 100 - tracked_fraction entered across the domain boundary"))
    path = args.out / "tracked_fraction_1990_2019.nc"
    tf.to_netcdf(path)
    print(f"written {path}")
    print(f"  all receptors 1990-2019: land {100 * regions[:, :, :C.OCEAN].sum() / den.sum():.1f} %, "
          f"ocean {100 * regions[:, :, C.OCEAN].sum() / den.sum():.1f} %, tracked fraction "
          f"{100 * regions.sum() / den.sum():.1f} %", flush=True)
    return lsm, src, tag_lat, tag_lon


def monthly_part(args, enc, grid=None):
    dm = C.open_store(args.monthly)
    if grid is None:
        lsm = dm.lsm.values.astype(bool)
        src = source_masks(lsm)
        tag_lat, tag_lon = dm.tag_lat.values.astype(float), dm.tag_lon.values.astype(float)
    else:
        lsm, src, tag_lat, tag_lon = grid
        assert np.array_equal(dm.tag_lat.values.astype(float), tag_lat), "yearly and monthly receptors differ"
        assert np.array_equal(dm.lsm.values.astype(bool), lsm), "yearly and monthly land masks differ"
    box = C.box_receptors(tag_lat, tag_lon, C.BOXES[C.ENSO_BOX])
    eb = dm.e_track.data[:, box]
    per_chunk = dm.e_track.data.chunks[1][0]                           # receptors per chunk
    read = len(np.unique(box // per_chunk)) * per_chunk * eb.shape[0] * C.NLAT * C.NLON * 4
    print(f"monthly store {args.monthly}: {dm.sizes['time']} months; {C.ENSO_BOX}, {len(box)} receptors in "
          f"{eb.npartitions} chunks, {read / GB:.0f} GB decompressed", flush=True)
    if args.dry_run:
        return

    W = C.region_weights(lsm, src)
    (regions,), secs = compute([by_region(eb, W)], args.workers)
    print(f"  monthly pass done in {secs / 60:.1f} min", flush=True)
    tp = dm.tagged_precip.values[:, box].astype(np.float64)
    out = xr.Dataset(
        {"e_track_by_region": (("time", "receptor", "region"), regions,
                               dict(long_name="e_track summed over the source cells of each region, each cell "
                                              "weighted by cos(latitude); time is the month of evaporation",
                                    units="mm (cos-latitude-weighted sum)")),
         "tagged_precip": (("time", "receptor"), tp,
                           dict(long_name="tagged precipitation; time is the month of precipitation", units="mm"))},
        coords={"time": dm.time.values, "receptor": box, "region": C.REGIONS,
                "tag_lat": ("receptor", tag_lat[box]), "tag_lon": ("receptor", tag_lon[box])},
        attrs=dict(region=f"{C.ENSO_BOX} {C.BOXES[C.ENSO_BOX]} (south, north, west, east)",
                   source=str(args.monthly), history="figures/derive.py"))
    path = args.out / "enso_box_monthly.nc"
    out.to_netcdf(path, encoding={"e_track_by_region": enc})
    print(f"written {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--yearly", default=C.YEARLY_STORE, help="yearly sums: URL, local store, or path with {year}")
    ap.add_argument("--monthly", default=C.MONTHLY_STORE, help="monthly sums: URL, local store, or path with {year}")
    ap.add_argument("--hybas", type=Path, default=C.HYBAS, help="HydroBASINS level 2 shapefile")
    ap.add_argument("--out", type=Path, default=C.DERIVED, help="folder for the derived files")
    ap.add_argument("--workers", type=int, default=8, help="dask threads")
    ap.add_argument("--part", choices=["all", "yearly", "monthly"], default="all")
    ap.add_argument("--dry-run", action="store_true", help="open the stores and report the read volume only")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    enc = dict(zlib=True, complevel=4)
    t0 = time.time()
    grid = None
    if args.part in ("all", "yearly"):
        grid = yearly_part(args, enc)
    if args.part in ("all", "monthly"):
        monthly_part(args, enc, grid)
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
