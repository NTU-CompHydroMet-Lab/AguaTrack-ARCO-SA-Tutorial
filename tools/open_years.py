"""Open several yearly AguaTrack-ARCO-SA daily stores as one dataset with a continuous time coordinate.

The daily data are published as one Zarr store per year. Nothing is downloaded until values are read.
Year boundaries need no special handling, because e_track is indexed by the day of evaporation: the
evaporation of 31 December that rains in January is in the store of the earlier year.

    import sys; sys.path.insert(0, "tools")
    from open_years import open_years
    ds = open_years(range(2010, 2013))
    field = ds.e_track.isel(tagging_mask=7000).sel(time="2011-01").sum("time").compute()

Pass root= to read a local copy of the stores, e.g. open_years([2011], root="/data/AguaTrack_ARCO_SA_daily"),
or to pin a revision of the Hugging Face repository, which goes into the path:
root="hf://datasets/AguaTrack/AguaTrack-ARCO-SA@<revision>/AguaTrack_ARCO_SA_daily".
"""
import xarray as xr

DAILY = "hf://datasets/AguaTrack/AguaTrack-ARCO-SA/AguaTrack_ARCO_SA_daily"


def open_years(years, root=DAILY, **kwargs):
    """Return one lazy xarray.Dataset holding the given years of the daily stores."""
    stores = [xr.open_zarr(f"{root}/{year}.zarr", **kwargs) for year in sorted(years)]
    return xr.concat(stores, dim="time", data_vars="minimal", coords="minimal", compat="override",
                     join="override")
