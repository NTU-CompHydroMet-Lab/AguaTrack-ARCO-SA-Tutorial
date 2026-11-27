"""Fig. A2, step 1: the budget terms of the tracking, reduced from the public daily store.

What it makes
  For every year and every receptor, the yearly sums of the two diagnostic variables that only the
  daily store holds, weighted by cos(latitude of the source cell), which stands in for the cell area
  on the regular 0.25 deg grid (the weighting of the WAM2layers progress report):
    gains   tagged moisture created where a storage would turn negative and is reset to zero
    losses  on the outermost ring of cells, tagged moisture that entered the domain across its
            boundary (the boundary inflow); in the interior, tagged moisture clipped where it would
            exceed the total moisture of the cell
  Each sum is split into the four edges of the ring (corners go to the north and south edges) and the
  interior. The script also keeps the field summed over all receptors, the number of non-zero daily
  interior values and the largest daily interior value of each receptor.

Inputs
  The public daily store on Hugging Face, AguaTrack/AguaTrack-ARCO-SA, AguaTrack_ARCO_SA_daily/{year}.zarr,
  variables gains, losses and tagged_precip. Each chunk is fetched over plain HTTPS, decoded in memory
  with the codec named in the array metadata and reduced; nothing but the results is written to disk.

Outputs, in --out (default figures/derived/closure/)
  {gains,losses}_{year}.npz  terms (25186, 7): north, south, west, east, interior, number of non-zero
                             daily interior values, largest daily interior value; field (301, 261),
                             the yearly sum over all receptors; columns; done (25186,), the receptors
                             that were computed
  tagged_precip_{year}.npy   yearly tagged precipitation of each receptor (mm)
  receptors.npz              tag_lat and tag_lon of the receptors

Usage
  python closure_compute_terms.py --years 1990-2019                     # the full pass of Fig. A2
  python closure_compute_terms.py --years 2005 --estimate               # read volume only, no download
  python closure_compute_terms.py --years 2005 --chunks 0 1250 2518 --out derived/closure_test
  --chunks takes receptor chunks (10 receptors each, 2519 in all) and is meant for checks: the other
  receptors stay NaN, `done` marks the ones computed, and closure_summarise.py refuses such files.

Cost
  This is a full pass over gains, losses and tagged_precip of the daily store for 1990-2019: 151,170
  chunk requests and 484 GB read (losses 471.5 GB, gains 12.0 GB, tagged_precip 0.9 GB; sizes from the
  Hugging Face treesize API, 21 Nov 2026). The anonymous Hugging Face limit is 3000 requests per 300 s,
  so the script paces itself at --rate requests per second (default 8). On the authors' machine, with 40
  processes and a connection of about 90 Mbit/s, gains took 5.5-11 min per year and losses 22-25 min
  per year, about 15 hours in all. losses is bound by the download, gains by the request rate. Each
  process holds one decoded chunk of about 1.2 GB plus temporaries, so allow about 2.5 GB of memory
  per process (--workers).

A check on three chunks of one year reads about 50 MB and takes about a minute.
"""
import argparse
import calendar
import json
import os
import time
from multiprocessing import Lock, Pool, Value
from pathlib import Path

import numpy as np
import requests
from numcodecs import Blosc

HERE = Path(__file__).resolve().parent
REPO_ID = "AguaTrack/AguaTrack-ARCO-SA"
STORE = "AguaTrack_ARCO_SA_daily/{year}.zarr"
N_REC, N_LAT, N_LON, CHUNK = 25186, 301, 261, 10
N_CHUNKS = -(-N_REC // CHUNK)                     # 2519, the last one holds 6 receptors
LAT = np.linspace(15.0, -60.0, N_LAT)
W = np.cos(np.deg2rad(LAT))
COLUMNS = ["north", "south", "west", "east", "interior", "n_nonzero_interior", "max_interior"]

_shared = {}                                      # request clock and its lock, shared by all processes
_session = None
_codec = Blosc()
_cfg = {}


def base_url(revision):
    return f"https://huggingface.co/datasets/{REPO_ID}/resolve/{revision}/{STORE}"


def _wait_for_slot():
    """Space the requests of all processes evenly at the chosen rate."""
    with _shared["lock"]:
        t = max(time.time(), _shared["slot"].value)
        _shared["slot"].value = t + 1.0 / _cfg["rate"]
    delay = t - time.time()
    if delay > 0:
        time.sleep(delay)


def _fetch(url):
    global _session
    if _session is None:
        _session = requests.Session()
        token = os.environ.get("HF_TOKEN")
        if token:
            _session.headers["Authorization"] = f"Bearer {token}"
    for attempt in range(12):
        _wait_for_slot()
        try:
            r = _session.get(url, timeout=(20, 300))
        except requests.RequestException:
            time.sleep(min(60, 2 ** attempt))
            continue
        if r.status_code == 200:
            return r.content
        if r.status_code == 429:                  # rate limit: wait as long as the server asks
            wait = 60
            for part in r.headers.get("ratelimit", "").split(";"):
                if part.startswith("t="):
                    wait = int(part[2:]) + 2
            time.sleep(wait)
            continue
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"giving up on {url}")


def check_metadata(year, var, revision):
    """Read zarr.json of the array and check the layout this script relies on. Returns the time length."""
    meta = json.loads(_fetch(f"{base_url(revision).format(year=year)}/{var}/zarr.json"))
    names = [c["name"] for c in meta["codecs"]]
    assert names == ["bytes", "blosc"], f"{var} {year}: unexpected codecs {names}"
    assert meta["data_type"] == "float32", meta["data_type"]
    assert meta["chunk_key_encoding"]["name"] == "default", meta["chunk_key_encoding"]
    n_time = meta["shape"][0]
    assert n_time == (366 if calendar.isleap(year) else 365), n_time
    shape = meta["chunk_grid"]["configuration"]["chunk_shape"]
    expected = [n_time, CHUNK, N_LAT, N_LON] if var != "tagged_precip" else [n_time, N_REC]
    assert shape == expected, f"{var} {year}: chunk shape {shape}"
    return n_time


def reduce_chunk(args):
    year, var, chunk, n_time = args
    url = f"{base_url(_cfg['revision']).format(year=year)}/{var}/c/0/{chunk}/0/0"
    a = np.frombuffer(_codec.decode(_fetch(url)), dtype="<f4").reshape(n_time, CHUNK, N_LAT, N_LON)
    n_valid = min(CHUNK, N_REC - chunk * CHUNK)
    m = a[:, :n_valid].sum(axis=0, dtype=np.float64)          # (receptor, lat, lon), summed over the year
    mw = m * W[None, :, None]
    out = np.zeros((n_valid, 7))
    out[:, 0] = mw[:, 0, :].sum(axis=1)                        # north edge (15 N), corners included
    out[:, 1] = mw[:, -1, :].sum(axis=1)                       # south edge (60 S), corners included
    out[:, 2] = mw[:, 1:-1, 0].sum(axis=1)                     # west edge (90 W)
    out[:, 3] = mw[:, 1:-1, -1].sum(axis=1)                    # east edge (25 W)
    out[:, 4] = mw[:, 1:-1, 1:-1].sum(axis=(1, 2))             # interior
    out[:, 5] = np.count_nonzero(a[:, :n_valid, 1:-1, 1:-1], axis=(0, 2, 3))   # non-zero daily interior values
    out[:, 6] = a[:, :n_valid, 1:-1, 1:-1].max(axis=(0, 2, 3))                 # largest daily interior value
    return chunk, out, m.sum(axis=0)


def _init(cfg, slot, lock):
    global _session
    _cfg.update(cfg)
    _shared.update(slot=slot, lock=lock)
    _session = None                               # each process opens its own connections


def run(outdir, var, year, chunks, workers, revision):
    target = outdir / f"{var}_{year}.npz"
    if target.exists():
        print(f"{target} exists, skipped", flush=True)
        return
    n_time = check_metadata(year, var, revision)
    t0 = time.time()
    terms = np.full((N_REC, 7), np.nan)
    field = np.zeros((N_LAT, N_LON))
    done = np.zeros(N_REC, bool)
    with Pool(workers, initializer=_init, initargs=(dict(_cfg), _shared["slot"], _shared["lock"])) as pool:
        tasks = ((year, var, c, n_time) for c in chunks)
        for i, (chunk, out, m) in enumerate(pool.imap_unordered(reduce_chunk, tasks, chunksize=1), 1):
            terms[chunk * CHUNK: chunk * CHUNK + len(out)] = out
            done[chunk * CHUNK: chunk * CHUNK + len(out)] = True
            field += m
            if i % 500 == 0:
                print(f"  {var} {year}: {i}/{len(chunks)} chunks, {time.time() - t0:.0f}s", flush=True)
    assert not np.isnan(terms[done]).any()
    np.savez_compressed(target, terms=terms, field=field, columns=np.array(COLUMNS), done=done)
    t = terms[done]
    print(f"{var} {year} done in {time.time() - t0:.0f}s, {done.sum()} receptors; weighted total {t[:, :5].sum():.6g}, "
          f"ring {t[:, :4].sum():.6g}, interior {t[:, 4].sum():.6g}", flush=True)


def tagged_precip(outdir, year, revision):
    target = outdir / f"tagged_precip_{year}.npy"
    if target.exists():
        return
    n_time = check_metadata(year, "tagged_precip", revision)
    url = f"{base_url(revision).format(year=year)}/tagged_precip/c/0/0"
    a = np.frombuffer(_codec.decode(_fetch(url)), dtype="<f4").reshape(n_time, N_REC)
    np.save(target, a.sum(axis=0, dtype=np.float64))


def receptors(outdir, revision):
    """tag_lat and tag_lon of the receptors, read with xarray (two small arrays)."""
    target = outdir / "receptors.npz"
    if target.exists():
        return
    import xarray as xr
    ds = xr.open_zarr(f"hf://datasets/{REPO_ID}/{STORE.format(year=2005)}", storage_options={"revision": revision})
    np.savez_compressed(target, tag_lat=ds.tag_lat.values, tag_lon=ds.tag_lon.values)


def estimate(variables, years, revision):
    """Read volume of a pass from the Hugging Face treesize API, without downloading any chunk."""
    s = requests.Session()
    total = 0
    for var in variables + ["tagged_precip"]:
        v = 0
        for y in years:
            r = s.get(f"https://huggingface.co/api/datasets/{REPO_ID}/treesize/{revision}/{STORE.format(year=y)}/{var}", timeout=60)
            r.raise_for_status()
            v += r.json()["size"]
        total += v
        print(f"{var:>14}: {v / 1e9:8.2f} GB over {len(years)} year(s)")
    n_req = len(years) * (len(variables) * N_CHUNKS + 1)
    print(f"{'total':>14}: {total / 1e9:8.2f} GB in {n_req} requests")


def parse_years(spec):
    out = []
    for part in spec:
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", nargs="+", default=["1990-2019"], help="years or ranges, e.g. 1990-2019 or 2005 2010")
    p.add_argument("--variables", nargs="+", default=["gains", "losses"], choices=["gains", "losses"])
    p.add_argument("--out", type=Path, default=HERE / "derived" / "closure")
    p.add_argument("--chunks", type=int, nargs="+", help="receptor chunks to compute (for checks); default all 2519")
    p.add_argument("--workers", type=int, default=8, help="processes; about 2.5 GB of memory each")
    p.add_argument("--rate", type=float, default=8.0, help="requests per second, all processes together")
    p.add_argument("--revision", default="main", help="revision of the Hugging Face dataset")
    p.add_argument("--estimate", action="store_true", help="print the read volume and exit")
    a = p.parse_args()
    years = parse_years(a.years)
    if a.estimate:
        estimate(a.variables, years, a.revision)
        raise SystemExit
    _init(dict(rate=a.rate, revision=a.revision), Value("d", 0.0), Lock())
    a.out.mkdir(parents=True, exist_ok=True)
    chunks = sorted(set(a.chunks)) if a.chunks else list(range(N_CHUNKS))
    receptors(a.out, a.revision)
    for var in a.variables:
        for year in years:
            tagged_precip(a.out, year, a.revision)
            run(a.out, var, year, chunks, a.workers, a.revision)
    print("ALL DONE", flush=True)
