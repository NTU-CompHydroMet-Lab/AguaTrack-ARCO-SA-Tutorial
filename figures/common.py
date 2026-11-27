"""Shared settings for the scripts that reproduce figures and tables of the AguaTrack-ARCO-SA data paper.

What it holds: the default data locations, the grids, the 13 countries of Table 3, the showcase
regions of Table 5, the country and basin masks, the functions that open the published stores, and
the map style of the figures.
Inputs: none of its own. The country polygons are Natural Earth 1:50m, which regionmask downloads on
first use (a few MB); the La Plata basin is HydroBASINS level 2, shipped in ../data/.
Usage: imported by the other scripts in this folder (python <script>.py from any directory).
Cost: none.
"""
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------
# Locations. Every script takes these as command-line options; these are the defaults.
# ----------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DERIVED = HERE / "derived"          # small files computed by derive.py and derive_link.py
OUTPUT = HERE / "output"            # figures (PDF and PNG) and tables (CSV)

# The published yearly and monthly sums on Hugging Face (one consolidated store each, 1990-2019).
# A local copy works too: the consolidated store, or one store per year with {year} in the path,
# e.g. /data/yearly/{year}_yearly_sum.zarr.
YEARLY_STORE = "hf://datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated/AguaTrack_ARCO_SA_yearly.zarr"
MONTHLY_STORE = "hf://datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated/AguaTrack_ARCO_SA_monthly.zarr"

# HydroBASINS level 2 for South America, shipped with this repository.
HYBAS = REPO / "data" / "hybas_sa_lev02_v1c" / "hybas_sa_lev02_v1c.shp"

# Link et al. (2020), WAM2layers v2 at 1.5 deg (PANGAEA, doi:10.1594/PANGAEA.908705). Not shipped:
# download it as described in README.md and unpack it here, or pass --link. The folder must hold
# Dataset/ and Dataset_inter-annual/ as they come out of the two ZIP files.
LINK_ROOT = REPO / "data" / "Link2020"

# ----------------------------------------------------------------------------------------------
# Grids
# ----------------------------------------------------------------------------------------------
YEARS = list(range(1990, 2020))
LAT = 15.0 - 0.25 * np.arange(301)          # 15 N ... 60 S, as in the stores (descending)
LON = -90.0 + 0.25 * np.arange(261)         # 90 W ... 25 W
NLAT, NLON = LAT.size, LON.size
N_RECEPTORS = 25186

COUNTRIES = ["Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador", "French Guiana",
             "Guyana", "Paraguay", "Peru", "Suriname", "Uruguay", "Venezuela"]
# Source regions of the derived files: land of each of the 13 countries, other land inside the
# domain, and ocean inside the domain. Together they cover every source cell of the domain.
REGIONS = COUNTRIES + ["Other land", "Ocean"]
OTHER_LAND, OCEAN = 13, 14

# Regions of Table 5 (showcase partition). Boxes are (south, north, west, east) in degrees and select
# receptors by cell centre; cities select the nearest receptor.
BOXES = {
    "Serra do Mar box": (-23.5, -21.5, -44.0, -41.0),
    "Central Chile box": (-38.0, -30.0, -75.0, -68.0),
    "Central-south Chile box": (-38.0, -35.0, -72.0, -70.0),
}
CITIES = {
    "Manaus": (-3.10, -60.02),
    "Santa Cruz": (-17.80, -63.20),
    "Sao Paulo": (-23.55, -46.63),
    "Santiago": (-33.45, -70.67),
    "Buenos Aires": (-34.60, -58.40),
    "Viedma": (-40.82, -63.00),
}
ENSO_BOX = "Central-south Chile box"    # the box whose monthly sums derive.py keeps


def box_receptors(tag_lat, tag_lon, box):
    """Indices of the receptors whose cell centre lies inside box = (south, north, west, east)."""
    s, n, w, e = box
    return np.flatnonzero((tag_lat >= s) & (tag_lat <= n) & (tag_lon >= w) & (tag_lon <= e))


def nearest_receptor(tag_lat, tag_lon, lat, lon):
    return int(np.argmin((tag_lat - lat) ** 2 + (tag_lon - lon) ** 2))


# ----------------------------------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------------------------------
def country_of_points(lat, lon):
    """0 = none of the 13 countries, k + 1 = COUNTRIES[k]; points by their centre (lon in -180..180).

    Natural Earth 1:50m via regionmask. French Guiana is the part of the France polygon north of 0 N
    and west of 50 W.
    """
    import warnings

    import regionmask
    import shapely

    with warnings.catch_warnings():       # the warning is about land_50 near 90 S, not used here
        warnings.simplefilter("ignore", UserWarning)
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


def laplata_geometry(hybas=HYBAS):
    """La Plata basin with its adjoining coastal basins: HydroBASINS level 2, Pfafstetter code 64."""
    import cartopy.io.shapereader as shpreader

    return [r.geometry for r in shpreader.Reader(str(hybas)).records() if r.attributes["PFAF_ID"] == 64][0]


def laplata_mask(lat, lon, hybas=HYBAS):
    import shapely

    return shapely.contains_xy(laplata_geometry(hybas), np.asarray(lon, float), np.asarray(lat, float))


def link_index(lat, lon):
    """Row and column of the 1.5 deg cell of Link et al. (2020) that contains each point.

    That grid has 107 rows from 79.5 N to 79.5 S and 240 columns from 0 to 358.5 E (cell centres).
    """
    i = np.rint((79.5 - np.asarray(lat)) / 1.5).astype(int)
    j = np.rint(np.mod(np.asarray(lon), 360.0) / 1.5).astype(int) % 240
    return i, j


# ----------------------------------------------------------------------------------------------
# Published stores
# ----------------------------------------------------------------------------------------------
def open_store(path, years=YEARS):
    """Open the yearly or monthly sums lazily: Hugging Face, a local consolidated copy, or per-year stores.

    With {year} in path, one store per year is opened and joined along time.
    """
    import xarray as xr

    path = str(path)
    if "{year}" in path:
        parts = [xr.open_zarr(path.format(year=y)) for y in years]
        ds = xr.concat(parts, dim="time", data_vars="minimal", coords="minimal", compat="override",
                       join="override")
    elif path.startswith("hf://"):
        ds = xr.open_zarr(path, storage_options={"revision": "main"})
    else:
        ds = xr.open_zarr(path)
    ds = ds.sel(time=ds.time.dt.year.isin(list(years)))
    assert ds.sizes["tagging_mask"] == N_RECEPTORS and ds.sizes["latitude"] == NLAT and ds.sizes["longitude"] == NLON
    assert np.allclose(ds.latitude.values, LAT) and np.allclose(ds.longitude.values, LON)
    return ds


def region_weights(lsm, source_country):
    """Matrix (NLAT * NLON, 15) that turns an e_track field into sums over the 15 source regions.

    Each source cell is weighted by cos(latitude), which is proportional to its area on the regular
    0.25 deg grid, so that the sums are volumes up to a constant factor.
    """
    w = np.cos(np.deg2rad(LAT))[:, None] * np.ones((1, NLON))
    W = np.zeros((NLAT * NLON, len(REGIONS)))
    for k in range(len(COUNTRIES)):
        W[:, k] = ((source_country == k + 1) * w).ravel()
    W[:, OTHER_LAND] = ((lsm & (source_country == 0)) * w).ravel()
    W[:, OCEAN] = ((~lsm) * w).ravel()
    return W


def load_derived(path=None):
    """The yearly derived file of derive.py, fully loaded."""
    import xarray as xr

    return xr.load_dataset(path or DERIVED / "sources_by_region_yearly.nc")


# ----------------------------------------------------------------------------------------------
# Figure style, as in the manuscript
# ----------------------------------------------------------------------------------------------
EXT = [-90, -25, -60, 15]
INK, MUTED = "#1f2937", "#6b7280"


def use_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 18, "axes.titlesize": 18, "axes.labelsize": 18,
                         "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15})


def style(ax, left=True, bottom=True, ext=EXT, step=10):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.ticker as mticker

    ax.coastlines(resolution="50m", color="black", linewidth=0.7)
    ax.add_feature(cfeature.BORDERS, linewidth=0.35, edgecolor="gray")
    ax.set_extent(ext, crs=ccrs.PlateCarree())
    gl = ax.gridlines(draw_labels=True, linewidth=0.0)
    gl.top_labels = gl.right_labels = False
    gl.left_labels, gl.bottom_labels = left, bottom
    gl.xlocator = mticker.FixedLocator(np.arange(-180, 181, step))
    gl.ylocator = mticker.FixedLocator(np.arange(-90, 91, step))
    gl.xlabel_style = gl.ylabel_style = {"size": 14}


def tag(ax, s):
    ax.text(0.0, 1.015, s, transform=ax.transAxes, fontsize=19, va="bottom", ha="left")


def edges(c, d):
    """Cell edges from cell centres c with spacing d, ascending or descending."""
    c = np.asarray(c)
    return np.concatenate([c - d / 2, [c[-1] + d / 2]]) if c[1] > c[0] else np.concatenate([c + d / 2, [c[-1] - d / 2]])


def save(fig, name, out=OUTPUT, dpi=150):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight")
    print(f"written {out / name}.pdf and .png")
