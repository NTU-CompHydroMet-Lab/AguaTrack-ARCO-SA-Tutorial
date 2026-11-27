"""Download the files of Link et al. (2020) that derive_link.py needs, without the whole 75 GB archive.

What it makes: under --to (default ../data/Link2020), the 13 files of the WAM2layers v2 dataset
listed in derive_link.py, with the folder layout of the original ZIP files (Dataset/... and
Dataset_inter-annual/...). Files already present are skipped.

Inputs: the two ZIP files of Link et al. (2020) on the PANGAEA server, doi:10.1594/PANGAEA.908705
(basic dataset, 74.7 GB, and inter-annual dataset, 84 MB). The server accepts HTTP range requests, so
only the needed members are read from inside the archives.

Usage:
  python get_link2020.py [--to DIR]

Cost: about 1.9 GB downloaded, in 8 MB requests; about 20-30 minutes. PANGAEA keeps some files on tape
and answers 503 for a few minutes while it loads them; the script waits and retries.
Needs only the Python standard library, and numpy through common.py.
"""
import argparse
import io
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SERVER = "https://hs.pangaea.de/model/WAM-2layers/Link-etal_2019"
FD = "Dataset/Further data/"
WANTED = {
    f"{SERVER}/Dataset.zip": [
        FD + "cell_latitudes.npy", FD + "cell_longitudes.npy", FD + "considered_cells.npy",
        FD + "grid_cells_all.npy", FD + "A_gridcell.npy", FD + "Country_IDs.npy",
        FD + "Country_boundaries/countries_final.shp", FD + "Country_boundaries/countries_final.shx",
        FD + "Country_boundaries/countries_final.dbf", FD + "Country_boundaries/countries_final.prj",
        "Dataset/Matrices/Land_cell_to_grid(Era_Int_2001_2018)/Era_Int_2001_2018_matrix_yr.npy",
        "Dataset/Matrices/Country_to_grid(Era_Int_2001_2018)/Country_to_Grid_2001_2018_yr(Era_Int).npy",
    ],
    f"{SERVER}/Inter-annual/Dataset_inter-annual.zip": [
        "Dataset_inter-annual/Inter-annual raw data - P & E/P_per_year_per_month_2001_2018.npy",
    ],
}


def fetch(req, tries=30, wait=30):
    """Send an HTTP request and return the response body and headers, retrying on network errors and 5xx.

    PANGAEA answers 503 while it loads a file from tape, which can take some minutes; then it serves it.
    """
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), r.headers
        except OSError as err:            # includes HTTPError
            if attempt == tries - 1:
                raise
            if getattr(err, "code", None) == 503 and attempt == 0:
                print("  the server is loading the file from tape; waiting", flush=True)
            time.sleep(wait)


class RemoteFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(fetch(urllib.request.Request(url, method="HEAD"))[1]["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = fetch(urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}))[0]
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--to", type=Path, default=C.LINK_ROOT, help="folder to write Dataset/ and Dataset_inter-annual/ into")
    args = ap.parse_args()
    t0 = time.time()
    failed = []
    for url, members in WANTED.items():
        todo = [m for m in members if not (args.to / m).is_file()]
        if not todo:
            continue
        print(f"reading the file list of {url}", flush=True)
        try:
            archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=8 << 20))
            for m in todo:
                target = args.to / m
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                with archive.open(m) as src, open(part, "wb") as dst:      # the CRC is checked while reading
                    shutil.copyfileobj(src, dst, 8 << 20)
                part.rename(target)
                print(f"  {archive.getinfo(m).file_size / 1e6:8.1f} MB  {m}  ({time.time() - t0:.0f} s)", flush=True)
        except OSError as err:
            print(f"  could not read {url}: {err}", flush=True)
            failed.append(url)
    if failed:
        sys.exit(f"PANGAEA did not serve {len(failed)} archive(s); it may still be loading them from tape. "
                 f"Run this script again later: the files already in {args.to} are kept.")
    print(f"done in {(time.time() - t0) / 60:.1f} min; files are in {args.to}")


if __name__ == "__main__":
    main()
