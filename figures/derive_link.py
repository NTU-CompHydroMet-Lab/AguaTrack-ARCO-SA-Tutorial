"""Step 2: the numbers taken from the WAM2layers v2 dataset of Link et al. (2020), for Figs. 2 and A3 and Table 3.

What it makes: figures/derived/link_v2.npz, under 1 MB, with
  landfrac     land-area fraction of every 1.5 deg cell (107 x 240), from the authors' country polygons
  lf_all       for every 1.5 deg receptor cell, the precipitation (m3/yr) from land evaporation anywhere on
               Earth, each source cell weighted by its land fraction, as the authors' country tables do
  lf_dom       the same from land inside the AguaTrack-ARCO-SA domain (15 N-60 S, 90 W-25 W, by source
               cell centre)
  P, A         precipitation (m3/yr, 2001-2018 mean) and cell area (m2 per latitude row)
  f_lk, f_lp   area fraction of every South American cell in each of the 13 countries (authors' polygons)
               and in the La Plata basin (HydroBASINS level 2, Pfafstetter 64)
  lp_src       the La Plata source field: land evaporation of every source cell that rains on the basin
  tes_all, tes_dom, cies   country values (% of precipitation) for Table 3
  laplata      La Plata: % of precipitation from land on Earth and from land inside our domain
and the grid (lat, lon180, cell_type, src_lat, src_lon, src_row, lf).

Inputs, under --link (default ../data/Link2020): the files of the two ZIP archives of Link et al.
(2020), PANGAEA, doi:10.1594/PANGAEA.908705, unpacked as they come:
  Dataset/Further data/  cell_latitudes.npy, cell_longitudes.npy, considered_cells.npy,
                         grid_cells_all.npy, A_gridcell.npy, Country_IDs.npy,
                         Country_boundaries/countries_final.shp (.shx, .dbf, .prj)
  Dataset/Matrices/Land_cell_to_grid(Era_Int_2001_2018)/Era_Int_2001_2018_matrix_yr.npy     (1.8 GB)
  Dataset/Matrices/Country_to_grid(Era_Int_2001_2018)/Country_to_Grid_2001_2018_yr(Era_Int).npy
  Dataset_inter-annual/Inter-annual raw data - P & E/P_per_year_per_month_2001_2018.npy
and HydroBASINS level 2 (--hybas, default ../data/hybas_sa_lev02_v1c/).

Usage:
  python derive_link.py --link /path/to/Link2020

Cost: reads about 1.9 GB; about 1 minute and 4 GB of memory on one core.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def land_fraction(shp):
    """Land-area fraction of every 1.5 deg cell: the country polygons rasterised on a 0.05 deg grid."""
    import warnings

    import cartopy.io.shapereader as shpreader
    import regionmask

    warnings.filterwarnings("ignore", message="The ``method`` argument", category=FutureWarning)
    geoms = [r.geometry for r in shpreader.Reader(str(shp)).records()]
    reg = regionmask.Regions(outlines=geoms, overlap=False)
    lat = 80.25 - 0.025 - 0.05 * np.arange(107 * 30)
    lon = -0.75 + 0.025 + 0.05 * np.arange(240 * 30)
    lon = np.where(lon > 180, lon - 360, lon)
    frac = np.zeros((107, 240))
    for b in range(0, 107 * 30, 300):                      # in latitude bands to keep memory small
        land = ~np.isnan(reg.mask(lon, lat[b:b + 300], method="rasterize").values)
        frac[b // 30:(b + 300) // 30] = land.reshape(-1, 30, 240, 30).mean(axis=(1, 3))
    return frac


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--link", type=Path, default=C.LINK_ROOT, help="folder holding Dataset/ and Dataset_inter-annual/")
    ap.add_argument("--hybas", type=Path, default=C.HYBAS, help="HydroBASINS level 2 shapefile")
    ap.add_argument("--out", type=Path, default=C.DERIVED, help="folder for link_v2.npz")
    args = ap.parse_args()
    fd = args.link / "Dataset" / "Further data"
    if not fd.is_dir():
        sys.exit(f"Link et al. (2020) data not found under {args.link}. See README.md, or pass --link.")
    import cartopy.io.shapereader as shpreader
    import shapely

    t0 = time.time()
    shp = fd / "Country_boundaries" / "countries_final.shp"
    landfrac = land_fraction(shp)
    print(f"land fraction done in {time.time() - t0:.0f} s", flush=True)

    lat = np.load(fd / "cell_latitudes.npy")
    lon = np.load(fd / "cell_longitudes.npy")
    lon180 = np.where(lon > 180, lon - 360, lon)
    cc = np.load(fd / "considered_cells.npy")                  # rows and columns of the land source cells
    info = np.load(fd / "grid_cells_all.npy")                  # cell type, ..., latitude, longitude
    assert np.allclose(info[2], np.repeat(lat, 240)) and np.allclose(info[3], np.tile(lon, 107))
    M = np.load(args.link / "Dataset/Matrices/Land_cell_to_grid(Era_Int_2001_2018)/Era_Int_2001_2018_matrix_yr.npy")
    C2G = np.load(args.link / "Dataset/Matrices/Country_to_grid(Era_Int_2001_2018)/Country_to_Grid_2001_2018_yr(Era_Int).npy")
    link_names = list(np.load(fd / "Country_IDs.npy")[1:, 1])
    P = np.load(args.link / "Dataset_inter-annual/Inter-annual raw data - P & E/P_per_year_per_month_2001_2018.npy")
    P = P.sum(axis=1).mean(axis=0).ravel()                     # m3/yr, 2001-2018 mean
    A = np.load(fd / "A_gridcell.npy")[:, 0]                   # m2 per latitude row

    src_lat, src_lon = lat[cc[0]], lon180[cc[1]]
    src_dom = (src_lat <= 15) & (src_lat >= -60) & (src_lon >= -90) & (src_lon <= -25)
    lf = landfrac[cc[0], cc[1]]                                # land fraction of each source cell
    lf_all = M @ lf
    lf_dom = M[:, src_dom] @ lf[src_dom]

    # Area fractions of the South American cells in each polygon, from 30 x 30 points per cell.
    rows = np.nonzero((lat <= 16.5) & (lat >= -61.5))[0]
    cols = np.nonzero((lon180 >= -94.5) & (lon180 <= -22.5))[0]
    sub = (np.arange(30) + 0.5) / 30 * 1.5 - 0.75
    cells = [(i, j) for i in rows for j in cols]
    plat = np.array([lat[i] + sub[:, None] * np.ones((1, 30)) for i, j in cells])
    plon = np.array([lon180[j] + np.ones((30, 1)) * sub[None, :] for i, j in cells])
    cell_idx = np.array([i * 240 + j for i, j in cells])
    polys = {r.attributes["NAME"]: r.geometry for r in shpreader.Reader(str(shp)).records()}
    f_lk = np.zeros((len(C.COUNTRIES), 25680))
    for k, n in enumerate(C.COUNTRIES):
        f_lk[k, cell_idx] = shapely.contains_xy(polys[n], plon, plat).mean(axis=(1, 2))
    f_lp = np.zeros(25680)
    f_lp[cell_idx] = C.laplata_mask(plat, plon, args.hybas).mean(axis=(1, 2))

    tes_all, tes_dom, cies = [], [], []
    for k, n in enumerate(C.COUNTRIES):
        f = f_lk[k]
        p = (f * P).sum()
        tes_all.append(100 * (f * C2G.sum(axis=1)).sum() / p)   # all land on Earth, the authors' table
        tes_dom.append(100 * (f * lf_dom).sum() / p)            # land inside our domain, same weights
        cies.append(100 * (f * C2G[:, link_names.index(n)]).sum() / p)
    plp = (f_lp * P).sum()
    laplata = np.array([100 * (f_lp * lf_all).sum() / plp, 100 * (f_lp * lf_dom).sum() / plp])
    lp_src = (f_lp[:, None] * M).sum(axis=0) * lf               # land part of each source cell, m3/yr

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "link_v2.npz"
    np.savez_compressed(path, landfrac=landfrac, lat=lat, lon180=lon180, P=P, A=A, cell_type=info[0], lf=lf,
                        src_lat=src_lat, src_lon=src_lon, src_row=cc[0], lf_all=lf_all, lf_dom=lf_dom, f_lk=f_lk,
                        f_lp=f_lp, lp_src=lp_src, countries=np.array(C.COUNTRIES), tes_all=np.array(tes_all),
                        tes_dom=np.array(tes_dom), cies=np.array(cies), laplata=laplata)
    print(f"written {path} in {time.time() - t0:.0f} s")
    print(f"{'Country':<14}{'TES all land':>14}{'TES in domain':>15}{'CIES':>7}")
    for k, n in enumerate(C.COUNTRIES):
        print(f"{n:<14}{tes_all[k]:14.1f}{tes_dom[k]:15.1f}{cies[k]:7.1f}")
    print(f"La Plata: land on Earth {laplata[0]:.1f} %, land inside our domain {laplata[1]:.1f} %")


if __name__ == "__main__":
    main()
