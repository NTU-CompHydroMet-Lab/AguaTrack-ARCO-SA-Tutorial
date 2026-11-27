"""Shared settings for the resolution test of AguaTrack-ARCO-SA.

The test answers Referee 2 (RC2-22): how much do the tracked sources change when WAM2layers v3 is
forced with ERA5 at a coarser resolution, everything else unchanged? The WAM2layers-preprocessed
ERA5 files (0.25 deg, hourly) are cut to the South American domain and block-averaged to 0.5, 1.0
and 1.5 deg. WAM2layers v3.3.1 then tracks every receptor cell of each grid separately, backward,
with the settings of the published dataset, and the results are compared with the published
0.25 deg dataset region by region.

Steps, each a script in this folder:
  1. coarsen_inputs.py   cut and coarsen the preprocessed input
  2. make_masks.py       cell areas, land fractions and receptor regions on every grid
  3. run_cells.py        one `wam2layers track` run per receptor cell, summed by year
  4. compare.py          TES, CIES and tracked fraction against the published 0.25 deg dataset
"""
from pathlib import Path

import numpy as np
import xarray as xr

# ----------------------------------------------------------------------------------------------
# Paths. All can be overridden on the command line of each script.
# ----------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
# The 0.25 deg preprocessed ERA5 input, one file per day, {date}_fluxes_storages.nc, as written by
# `wam2layers preprocess era5 ../tracking/config.yaml`. Files in one subfolder per year also work.
GLOBAL_INPUT = REPO / "tracking" / "preprocessed_data"
WORK = HERE / "work"                                                      # inputs, masks, runs, results
# The published yearly sums: the consolidated store on Hugging Face, a local copy of it, or one
# store per year with {year} in the path.
YEARLY_STORE = "hf://datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated/AguaTrack_ARCO_SA_yearly.zarr"
HYBAS = REPO / "data" / "hybas_sa_lev02_v1c" / "hybas_sa_lev02_v1c.shp"   # HydroBASINS level 2

# ----------------------------------------------------------------------------------------------
# Grids
# ----------------------------------------------------------------------------------------------
# Published domain: 15 N - 60 S, 90 W - 25 W at 0.25 deg (301 x 261 grid points).
PUB_LAT = 15.0 - 0.25 * np.arange(301)
PUB_LON = -90.0 + 0.25 * np.arange(261)

# Test domain: the published domain trimmed to whole 12 x 12 blocks of 0.25 deg cells, so that the
# 0.5, 1.0 and 1.5 deg grids (2, 4 and 6 cells per side) all cover exactly the same area. The 15 N
# row, which holds no receptors, is dropped, and three 0.25 deg columns of Pacific are added in the
# west. Outer edges: 14.875 N, 60.125 S, 90.875 W, 24.875 W.
FINE_LAT = 14.75 - 0.25 * np.arange(300)      # 14.75 ... -60.00
FINE_LON = -90.75 + 0.25 * np.arange(264)     # -90.75 ... -25.00
ROW0 = 1                                      # FINE_LAT[0] is PUB_LAT[1]
COL0 = 3                                      # FINE_LON[3] is PUB_LON[0]
BBOX = [-90.875, -60.125, -24.875, 14.875]    # west, south, east, north, the same for every grid

FACTORS = {0.25: 1, 0.5: 2, 1.0: 4, 1.5: 6}   # grid spacing -> 0.25 deg cells per side


def res_name(res: float) -> str:
    """Folder name of a grid, e.g. 1.5 -> '1p50deg'."""
    return f"{res:.2f}deg".replace(".", "p")


def axes(res: float):
    """Cell-centre latitude and longitude of the test grid at resolution res (float32, as the input)."""
    k = FACTORS[res]
    lat = FINE_LAT.reshape(-1, k).mean(axis=1)
    lon = FINE_LON.reshape(-1, k).mean(axis=1)
    return lat.astype("float32"), lon.astype("float32")


def cell_area(lat, res: float):
    """Area of the cells of a regular grid in m2, one value per latitude (exact on the sphere)."""
    r = 6.371e6
    lat = np.asarray(lat, dtype="float64")
    north = np.deg2rad(np.minimum(lat + res / 2, 90.0))
    south = np.deg2rad(np.maximum(lat - res / 2, -90.0))
    return r**2 * np.deg2rad(res) * (np.sin(north) - np.sin(south))


def block_mean(a, k: int, row_weights=None):
    """Mean over k x k blocks of the last two axes of a.

    With row_weights (one per row of a, e.g. cell areas) the mean is area-weighted, which keeps the
    totals of quantities given per unit area (storages, evaporation, precipitation). Without, it is
    a plain mean, used for the layer fluxes, which are given per unit length of cell edge.
    """
    if k == 1:
        return np.asarray(a)
    *lead, ny, nx = a.shape
    b = np.asarray(a).reshape(*lead, ny // k, k, nx // k, k)
    if row_weights is None:
        return b.mean(axis=(-3, -1))
    w = np.asarray(row_weights, dtype="float64").reshape(ny // k, k)[:, :, None, None]
    total = (b * w).sum(axis=(-3, -1))
    return total / (w.sum(axis=1)[:, 0, 0] * k)[:, None]


def cell_list(grid):
    """Row and column of every cell that holds receptors, in row-major order; the cell number is the
    position in this list. grid is the grid.nc of make_masks.py for one resolution."""
    share = grid.region_mask.sel(region="all_receptors").values
    rows, cols = np.nonzero(share > 0)
    return rows, cols


def to_fine(field_pub):
    """Place a field on the published 0.25 deg grid (..., 301, 261) onto the test grid (..., 300, 264).

    The 15 N row is dropped and the three added western columns are set to zero.
    """
    field_pub = np.asarray(field_pub)
    out = np.zeros(field_pub.shape[:-2] + (300, 264), dtype=field_pub.dtype)
    out[..., :, COL0:] = field_pub[..., ROW0:, :]
    return out


# ----------------------------------------------------------------------------------------------
# Receptor regions: the 13 countries of Table 3, the La Plata basin and all receptors, defined as in
# the paper (Natural Earth 1:50m by cell centre; French Guiana is France north of 0 N and west of
# 50 W; La Plata is HydroBASINS level 2, Pfafstetter 64).
# ----------------------------------------------------------------------------------------------
COUNTRIES = ["Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador", "French Guiana",
             "Guyana", "Paraguay", "Peru", "Suriname", "Uruguay", "Venezuela"]


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


REGIONS = ["all_receptors", "la_plata"] + [slug(c) for c in COUNTRIES]


def country_of_points(lat, lon):
    """0 = none of the 13 countries, k + 1 = COUNTRIES[k]."""
    import regionmask
    import shapely

    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_50
    polygons = dict(zip(countries.names, countries.polygons))
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    out = np.zeros(lat.shape, int)
    for k, name in enumerate(COUNTRIES):
        inside = shapely.contains_xy(polygons["France" if name == "French Guiana" else name], lon, lat)
        if name == "French Guiana":
            inside &= (lat > 0) & (lon < -50)
        out[inside & (out == 0)] = k + 1
    return out


def laplata_of_points(lat, lon):
    """True inside the La Plata basin (HydroBASINS level 2, Pfafstetter 64)."""
    import shapefile  # pyshp
    import shapely
    from shapely.geometry import shape

    with shapefile.Reader(str(HYBAS)) as reader:
        fields = [f[0] for f in reader.fields[1:]]
        geom = [shape(sr.shape.__geo_interface__) for sr in reader.shapeRecords()
                if dict(zip(fields, sr.record))["PFAF_ID"] == 64][0]
    return shapely.contains_xy(geom, np.asarray(lon, float), np.asarray(lat, float))


# ----------------------------------------------------------------------------------------------
# Periods. Tagging and tracking dates follow the published setup, where every day is tagged: the
# precipitation of the period is tagged, plus one month after it, so that evaporation late in the
# period that rains later is also tracked; the month after that is the warm-up month, discarded.
# Tagging starts at 00:10 of the first day, so that no step of the day before is tagged; it ends at
# 00:00 of the day after the last tagged day, which tags that day in full.
# ----------------------------------------------------------------------------------------------
PERIODS = {
    "2010": dict(years=(2010, 2010),
                 tracking_start_date="2010-01-01T00:00", tracking_end_date="2011-02-28T23:00",
                 tagging_start_date="2010-01-01T00:10", tagging_end_date="2011-02-01T00:00",
                 input_days=("2009-12-31", "2011-03-01")),
    "2001-2018": dict(years=(2001, 2018),
                      tracking_start_date="2001-01-01T00:00", tracking_end_date="2019-02-28T23:00",
                      tagging_start_date="2001-01-01T00:10", tagging_end_date="2019-02-01T00:00",
                      input_days=("2000-12-31", "2019-03-01")),
}

# Settings of the published dataset, kept unchanged at every resolution.
WAM2LAYERS_SETTINGS = dict(
    calendar="standard",
    tracking_direction="backward",
    periodic_boundary=False,
    input_frequency="1h",
    timestep=600,
    output_frequency="1D",
    restart=False,
    kvf=3.0,
    level_type="model_levels",
    levels=[20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120, 123, 125, 128, 130, 131, 132, 133, 134,
            135, 136, 137],
    level_layer_boundary=111,
    pressure_boundary_factor=0.72878581,
    pressure_boundary_offset=7438.803223,
)


def published_years(store: str, first: int, last: int) -> xr.Dataset:
    """The published yearly sums of the years first..last, lazily, with one time step per year."""
    if "{year}" in store:
        return xr.concat([xr.open_zarr(store.format(year=y), consolidated=True) for y in range(first, last + 1)],
                         dim="time", data_vars="minimal", coords="minimal", compat="override")
    return xr.open_zarr(store).sel(time=slice(f"{first}", f"{last}"))
