"""Step 2: cell areas, land fractions and receptor regions on every grid of the test.

The receptor cells (tag_lat, tag_lon) and the land mask (lsm) are read from one yearly store of the
published dataset, so the regions are exactly those of the paper. Countries and the La Plata basin are
assigned to receptor cells as in Table 3 (see common.py). On each coarse grid, the region mask of a
cell is the share of its area covered by the region's 0.25 deg receptor cells. The cells with a share
above zero for all receptors are the cells that run_cells.py tags, and compare.py weights the result
of each cell by its share of each region.

Writes {work}/masks/{res}/grid.nc: cell area, land fraction, land fraction of each of the 13
countries, and the region masks.

    python make_masks.py
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from common import (COUNTRIES, FACTORS, FINE_LAT, FINE_LON, PUB_LAT, PUB_LON, REGIONS, WORK,
                    YEARLY_STORE, axes, block_mean, cell_area, country_of_points, laplata_of_points,
                    published_years, res_name, slug, to_fine)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--store", default=YEARLY_STORE,
                        help="published yearly sums: consolidated store, or one store per year with {year}")
    args = parser.parse_args()

    store = published_years(args.store, 2010, 2010)   # receptors and land mask, the same in every year
    if not (np.allclose(store.latitude, PUB_LAT) and np.allclose(store.longitude, PUB_LON)):
        raise ValueError("the store is not on the published 0.25 deg grid")
    tag_lat = store.tag_lat.values.astype(float)
    tag_lon = store.tag_lon.values.astype(float)
    lsm = store.lsm.values.astype(bool)

    # Receptor cells on the test grid
    rows = np.rint((FINE_LAT[0] - tag_lat) / 0.25).astype(int)
    cols = np.rint((tag_lon - FINE_LON[0]) / 0.25).astype(int)
    if rows.min() < 0 or rows.max() >= 300 or cols.min() < 0 or cols.max() >= 264:
        raise ValueError("a receptor lies outside the test domain")
    if len(set(zip(rows, cols))) != len(rows):
        raise ValueError("two receptors share a grid cell")

    # Region of every receptor
    country = country_of_points(tag_lat, tag_lon)
    member = {"all_receptors": np.ones(len(tag_lat), bool), "la_plata": laplata_of_points(tag_lat, tag_lon)}
    for k, name in enumerate(COUNTRIES):
        member[slug(name)] = country == k + 1
    assert list(member) == REGIONS

    fine_masks = np.zeros((len(REGIONS), 300, 264), "float64")
    for r, region in enumerate(REGIONS):
        fine_masks[r, rows[member[region]], cols[member[region]]] = 1.0

    # Land, and the land of each country, as sources (the published lsm; the three added western
    # columns are ocean apart from a few Galapagos cells, and are counted as ocean)
    land_fine = to_fine(lsm).astype("float64")
    lon2, lat2 = np.meshgrid(FINE_LON, FINE_LAT)
    src_country = country_of_points(lat2, lon2)
    country_land_fine = np.stack([(src_country == k + 1) * land_fine for k in range(len(COUNTRIES))])

    weights = cell_area(FINE_LAT, 0.25)
    print(f"{len(tag_lat)} receptors; receptor cells per region:", flush=True)
    for region in REGIONS:
        print(f"  {region:<14} {member[region].sum():6d}", flush=True)

    for res, k in FACTORS.items():
        lat, lon = axes(res)
        if k == 1:
            lat, lon = FINE_LAT.astype("float32"), FINE_LON.astype("float32")
        coords = {"latitude": ("latitude", lat, {"units": "degrees_north"}),
                  "longitude": ("longitude", lon, {"units": "degrees_east"})}
        masks = block_mean(fine_masks, k, weights)
        folder = args.work / "masks" / res_name(res)
        folder.mkdir(parents=True, exist_ok=True)
        grid = xr.Dataset(
            {"cell_area": (("latitude",), cell_area(lat, res), {"units": "m2"}),
             "land_fraction": (("latitude", "longitude"), block_mean(land_fine, k, weights)),
             "country_land_fraction": (("country", "latitude", "longitude"),
                                       block_mean(country_land_fine, k, weights)),
             "region_mask": (("region", "latitude", "longitude"), masks)},
            coords=dict(coords, country=COUNTRIES, region=REGIONS))
        grid.to_netcdf(folder / "grid.nc")
        # The tagged area of each region must be the same on every grid
        area = (masks * cell_area(lat, res)[None, :, None]).sum(axis=(1, 2)) / 1e6
        print(f"{res_name(res)}: {masks.shape[1]} x {masks.shape[2]} cells, {(masks[0] > 0).sum()} holding "
              f"receptors; receptor area, all {area[0]:.4e} km2, La Plata {area[1]:.4e} km2", flush=True)


if __name__ == "__main__":
    main()
