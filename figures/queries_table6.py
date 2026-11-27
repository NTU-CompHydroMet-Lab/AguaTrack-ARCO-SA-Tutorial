"""Table 6: read volume of representative queries of e_track from the published stores.

What it makes
  The six rows of Table 6 of the paper, printed as a table:
    1  one receptor, 30-year sum           yearly store,  1 chunk  (three receptors)
    2  one receptor, one year by month     monthly store, 1 chunk  (three receptors, year 2000)
    3  one receptor, one day               daily store,   1 chunk  (three receptors, 11 April 2005)
    4  one receptor, 30 years              daily store,  30 chunks (two receptors)
    5  La Plata basin, 30-year sums        yearly store: the chunks that hold a La Plata receptor
    6  all receptors, one day              daily store: every e_track chunk of one year (2000)
  Rows 1-4 run the query with Xarray over the hf:// protocol, with four parallel reads, as a user would on
  a laptop; each query uses other receptors than the previous one, so that repeated chunks do not hit a
  cache. Rows 5 and 6 are arithmetic from the chunk sizes. Every volume is the size of the chunk objects
  touched, listed by the Hugging Face API, so it does not depend on the network. The run time of rows 1-4
  is printed as well, but depends mainly on the connection.

Inputs
  The aggregated stores (AguaTrackSA/AguaTrack-ARCO-SA-Aggregated) and the daily store
  (AguaTrack/AguaTrack-ARCO-SA) on Hugging Face; the La Plata basin is HydroBASINS level 2, Pfafstetter
  code 64, shipped with this repository in data/hybas_sa_lev02_v1c/, and its receptors are those whose
  centre lies inside it (5,175).

Usage
  python queries_table6.py                      # all rows; rows 1-4 download about 7 GB
  python queries_table6.py --sizes-only         # all rows from the chunk sizes, no data downloaded
  python queries_table6.py --rows 3             # run one query row (about 280 MB)

Cost
  Rows 1-4 read 69 chunks, 7.0 GB: about 15 min at 57 Mbit/s (2 Nov 2026). With --sizes-only, and
  for rows 5 and 6, only file listings are requested (a few seconds). Each daily chunk decompresses to
  about 1.2 GB in memory.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DAILY_REPO, AGG_REPO = "AguaTrack/AguaTrack-ARCO-SA", "AguaTrackSA/AguaTrack-ARCO-SA-Aggregated"
DAILY = "AguaTrack_ARCO_SA_daily/{year}.zarr"
YEARLY, MONTHLY = "AguaTrack_ARCO_SA_yearly.zarr", "AguaTrack_ARCO_SA_monthly.zarr"
# Receptors (tagging_mask index) spread over the continent; other ones for every query
REC = {1: [1000, 9000, 18000], 2: [1500, 9500, 18500], 3: [2000, 10000, 19000], 4: [6050, 21720]}
QUERIES = {1: ("One receptor, 30-year sum", "Yearly"), 2: ("One receptor, one year by month", "Monthly"),
           3: ("One receptor, one day", "Daily"), 4: ("One receptor, 30 years", "Daily"),
           5: ("La Plata basin ({n:,} receptors), 30-year sums", "Yearly"), 6: ("All receptors, one day", "Daily")}
api = HfApi()


def sizes(repo, paths, revision):
    """Sizes in bytes of files in a dataset repository, in the order given."""
    out = {}
    for k in range(0, len(paths), 500):
        for f in api.get_paths_info(repo, paths[k:k + 500], repo_type="dataset", revision=revision):
            out[f.path] = f.size
    missing = [p for p in paths if p not in out]
    assert not missing, f"not found: {missing[:3]}"
    return [out[p] for p in paths]


def folder_chunks(repo, folder, revision):
    """{chunk path: size} of every chunk object below a folder."""
    return {f.path: f.size for f in api.list_repo_tree(repo, folder, recursive=True, repo_type="dataset", revision=revision)
            if hasattr(f, "size") and "/c/" in f.path}


def open_store(repo, path, revision):
    import xarray as xr
    return xr.open_zarr(f"hf://datasets/{repo}/{path}", storage_options={"revision": revision})


def chunk_paths(row, i):
    """(repository, chunk paths) read by query `row` for receptor i."""
    if row == 1:
        return AGG_REPO, [f"{YEARLY}/e_track/c/0/{i // 100}/0/0"]
    if row == 2:
        return AGG_REPO, [f"{MONTHLY}/e_track/c/0/{i // 10}/0/0"]
    if row == 3:
        return DAILY_REPO, [f"{DAILY.format(year=2005)}/e_track/c/0/{i // 10}/0/0"]
    return DAILY_REPO, [f"{DAILY.format(year=y)}/e_track/c/0/{i // 10}/0/0" for y in range(1990, 2020)]


def run_query(row, i, revision):
    import dask
    if row == 1:
        open_store(AGG_REPO, YEARLY, revision).e_track.isel(tagging_mask=i).sum("time").compute()
    elif row == 2:
        open_store(AGG_REPO, MONTHLY, revision).e_track.isel(tagging_mask=i, time=slice(120, 132)).sum("latitude").sum("longitude").compute()
    elif row == 3:
        open_store(DAILY_REPO, DAILY.format(year=2005), revision).e_track.isel(tagging_mask=i, time=100).compute()
    else:
        ds = [open_store(DAILY_REPO, DAILY.format(year=y), revision).e_track.isel(tagging_mask=i) for y in range(1990, 2020)]
        dask.compute(*[d.sum("time") for d in ds])


def laplata_receptors(revision, hybas):
    import cartopy.io.shapereader as shpreader
    import shapely
    ds = open_store(AGG_REPO, YEARLY, revision)
    tag_lat, tag_lon = ds.tag_lat.values.astype(float), ds.tag_lon.values.astype(float)
    geom = [r.geometry for r in shpreader.Reader(str(hybas)).records() if r.attributes["PFAF_ID"] == 64][0]
    return np.nonzero(shapely.contains_xy(geom, tag_lon, tag_lat))[0]


def fmt(v, unit, digits):
    return f"{v / (1e6 if unit == 'MB' else 1e9):.{digits}f}"


def main(rows, sizes_only, revision, hybas, daily_year):
    import dask
    dask.config.set(scheduler="threads", num_workers=4)
    table = []
    for row in rows:
        name, store = QUERIES[row]
        if row <= 4:
            vols, n_chunks = [], None
            for i in REC[row]:
                repo, paths = chunk_paths(row, i)
                v = sum(sizes(repo, paths, revision))
                if sizes_only:
                    print(f"row {row}, receptor {i}: {len(paths)} chunk(s), {v / 1e6:.0f} MB", flush=True)
                else:
                    t = time.time()
                    run_query(row, i, revision)
                    print(f"row {row}, receptor {i}: {len(paths)} chunk(s), {v / 1e6:.0f} MB, {time.time() - t:.0f} s", flush=True)
                vols.append(v)
                n_chunks = len(paths)
            unit, digits = ("GB", 1) if row == 4 else ("MB", 0)
            vol = f"{fmt(min(vols), unit, digits)}--{fmt(max(vols), unit, digits)} {unit}"
        elif row == 5:
            lp = laplata_receptors(revision, hybas)
            name = name.format(n=len(lp))
            chunks = folder_chunks(AGG_REPO, f"{YEARLY}/e_track", revision)
            ids = np.unique(lp // 100)
            n_chunks = len(ids)
            v = sum(chunks[f"{YEARLY}/e_track/c/0/{k}/0/0"] for k in ids)
            print(f"row 5: {len(lp)} La Plata receptors in {n_chunks} of {len(chunks)} chunks of the yearly store, {v / 1e9:.1f} GB", flush=True)
            vol = f"{fmt(v, 'GB', 0)} GB"
        else:
            chunks = folder_chunks(DAILY_REPO, f"{DAILY.format(year=daily_year)}/e_track", revision)
            n_chunks, v = len(chunks), sum(chunks.values())
            print(f"row 6: all {n_chunks} chunks of e_track in the daily store of {daily_year}, {v / 1e9:.1f} GB", flush=True)
            vol = f"{fmt(v, 'GB', 0)} GB"
        table.append((name, store, f"{n_chunks:,}", vol))
    w = [max(len(r[k]) for r in table + [("Query", "Store", "Chunks read", "Volume")]) for k in range(4)]
    print()
    for r in [("Query", "Store", "Chunks read", "Volume")] + table:
        print(f"{r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]:>{w[2]}}  {r[3]:>{w[3]}}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], choices=range(1, 7))
    p.add_argument("--sizes-only", action="store_true", help="rows 1-4 from the chunk sizes, without reading data")
    p.add_argument("--revision", default="main", help="revision of the Hugging Face datasets")
    p.add_argument("--hybas", type=Path, default=REPO / "data" / "hybas_sa_lev02_v1c" / "hybas_sa_lev02_v1c.shp")
    p.add_argument("--daily-year", type=int, default=2000, help="year of the daily store for row 6")
    a = p.parse_args()
    main(a.rows, a.sizes_only, a.revision, a.hybas, a.daily_year)
