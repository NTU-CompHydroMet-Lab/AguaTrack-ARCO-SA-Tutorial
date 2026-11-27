"""Fig. A4 and Table 4, step 0: the global ERA5 land-sea mask at 0.25 deg.

What it makes
  derived/utrack/era5_lsm_025.npy: the ERA5 land-sea mask (`lsm`, land fraction 0-1), global, 721 x 1440,
  latitude 90 N to 90 S and longitude 0 to 359.75 E in steps of 0.25 deg, as float64. utrack_groups.py
  uses it for the land fraction of source cells outside the tracking domain (inside the domain it uses
  the land mask of the dataset).

Input
  The ARCO-ERA5 store on Google Cloud (Carver and Merose, 2023; https://github.com/google-research/arco-era5),
  the same source as the forcing of the dataset, read over plain HTTPS without credentials:
  gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3, variable land_sea_mask. The mask
  does not change in time; one hourly field (default 2008-01-01 00 UTC) is one chunk of 0.8 MB. The file
  used for the paper is identical, value for value, to the fields of 1990-01-01, 2008-01-01 and 2020-01-01.
  ERA5 is distributed by the Copernicus Climate Change Service under CC BY 4.0.

Usage
  python utrack_make_lsm.py [--out derived/utrack/era5_lsm_025.npy] [--time 2008-01-01T00]

Cost
  One request, 0.8 MB, a few seconds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import requests
from numcodecs import get_codec

HERE = Path(__file__).resolve().parent
ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
T0 = np.datetime64("1900-01-01T00")            # first time step of the ARCO-ERA5 store (hourly)


def main(out, when):
    meta = requests.get(f"{ARCO}/land_sea_mask/.zarray", timeout=60).json()
    assert meta["chunks"][1:] == [721, 1440] and meta["chunks"][0] == 1, meta["chunks"]
    assert meta["dtype"] == "<f4" and meta["filters"] is None, meta
    i = int((np.datetime64(when) - T0) / np.timedelta64(1, "h"))
    r = requests.get(f"{ARCO}/land_sea_mask/{i}.0.0", timeout=120)
    r.raise_for_status()
    lsm = np.frombuffer(get_codec(meta["compressor"]).decode(r.content), "<f4").reshape(721, 1440)
    assert np.isfinite(lsm).all() and lsm.min() >= 0 and lsm.max() <= 1
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, lsm.astype("float64"))
    print(f"written {out}: ERA5 land-sea mask of {when}, mean land fraction {lsm.mean():.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "derived" / "utrack" / "era5_lsm_025.npy")
    p.add_argument("--time", default="2008-01-01T00", help="hour of the field to read; the mask is the same in all")
    a = p.parse_args()
    main(a.out, a.time)
