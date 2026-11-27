"""Shared input of the UTrack scripts (utrack_groups.py, utrack_compare.py, utrack_table.py, utrack_plot.py).

What it holds: load_source_regions(), which reads the yearly source regions of every receptor of this
dataset and returns them under the names the UTrack scripts use.
Input, either of:
  figures/derived/sources_by_region_yearly.nc   written by derive.py of this folder (the default), or
  source_regions_1990_2019.npz                  the file of the paper's own analysis, with the same content
                                                (its regions hold 13 more columns, which are not used)
Usage: imported by the UTrack scripts; the path is their --source-regions option.
Cost: reads about 100 MB.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "derived" / "sources_by_region_yearly.nc"


def load_source_regions(path=DEFAULT):
    """dict with
    years (Y,), regions (Y, receptor, >= 15): cos(lat)-weighted e_track summed over the land of the 13
    countries (columns 0-12), other land inside the domain (13) and ocean inside the domain (14);
    tagged_precip (Y, receptor); laplata_field (Y, 301, 261): e_track summed over the La Plata receptors;
    laplata_receptors (indices); rec_country (receptor,), src_country (301, 261): 0 none, k = country k - 1;
    land (301, 261) bool; tag_lat, tag_lon; countries (13,)."""
    path = Path(path)
    if path.suffix == ".npz":
        return dict(np.load(path))
    import xarray as xr
    with xr.open_dataset(path) as ds:
        return dict(years=ds.year.values, regions=ds.e_track_by_region.values, tagged_precip=ds.tagged_precip.values,
                    laplata_field=ds.laplata_e_track.values, laplata_receptors=np.flatnonzero(ds.in_laplata.values),
                    rec_country=ds.receptor_country.values, src_country=ds.source_country.values,
                    land=ds.lsm.values.astype(bool), tag_lat=ds.tag_lat.values.astype(float),
                    tag_lon=ds.tag_lon.values.astype(float), countries=ds.region.values[:13].astype(str))
