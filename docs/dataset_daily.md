# Dataset: AguaTrack-ARCO-SA (daily)

WAM2layers v3 backward moisture tracking over South America, 0.25°, daily, 1990–2019.

- **Distribution**: [`AguaTrack/AguaTrack-ARCO-SA`](https://huggingface.co/datasets/AguaTrack/AguaTrack-ARCO-SA)
  on Hugging Face, in the sub-directory `AguaTrack_ARCO_SA_daily/`.
- **DOI**: [`10.57967/hf/8650`](https://doi.org/10.57967/hf/8650)
- **Layout**: one Zarr v3 store per year (`1990.zarr` … `2019.zarr`), Blosc compression (zstd, level 5,
  bit-shuffle) of float32 values.
- **Size**: 8.28 TB compressed. Uncompressed, `e_track`, `gains` and `losses` together would be 260 TB.
- **Aggregated stores**: monthly and yearly sums of `e_track` and `tagged_precip`, see
  [`dataset_aggregated.md`](dataset_aggregated.md).
- **Settings of the tracking**: [`../tracking/config.yaml`](../tracking/config.yaml) and Sect. 2.3 of the
  data paper.

## Opening

```python
import xarray as xr

# one year
ds = xr.open_zarr("hf://datasets/AguaTrack/AguaTrack-ARCO-SA/AguaTrack_ARCO_SA_daily/2011.zarr")

# several years as one dataset with a continuous time coordinate
import sys; sys.path.insert(0, "tools")
from open_years import open_years
ds_all = open_years(range(2010, 2013))
```

Nothing is downloaded until values are read. For a local copy, use paths on disk instead of the
`hf://` URLs. To pin a revision of the Hugging Face repository, write it into the URL:
`hf://datasets/AguaTrack/AguaTrack-ARCO-SA@<revision>/AguaTrack_ARCO_SA_daily/2011.zarr`.

## Schema (per year)

```
Dimensions:        (time: 365 or 366, tagging_mask: 25186, latitude: 301, longitude: 261)
Coordinates:
  * time           (time)         datetime64[ns]  YYYY-01-01 … YYYY-12-31, the day of evaporation
  * tagging_mask   (tagging_mask) int32           0 … 25185, one index per receptor cell
    tag_lat        (tagging_mask) float32         latitude of each receptor cell
    tag_lon        (tagging_mask) float32         longitude of each receptor cell
  * latitude       (latitude)     float32         +15.0 -> -60.0   [DESCENDING], source cells
  * longitude      (longitude)    float32         -90.0 -> -25.0   [ascending], source cells
Data variables:
    e_track        (time, tagging_mask, latitude, longitude)  float32
    gains          (time, tagging_mask, latitude, longitude)  float32
    losses         (time, tagging_mask, latitude, longitude)  float32
    tagged_precip  (time, tagging_mask)                       float32
```

## Variables

All variables are amounts per day, in kg m⁻², i.e. mm day⁻¹. `e_track`, `gains` and `losses` are per
unit area of the source cell; `tagged_precip` is per unit area of the receptor cell. Sums over cells
must therefore be weighted by cell area (the cosine of latitude on this grid).

| Variable | Meaning |
|---|---|
| `e_track` | Evaporation on day `time` at (`latitude`, `longitude`) that later precipitates on the receptor cell, on that day or on a later day. The only variable with source locations. |
| `losses` | On the outermost ring of grid cells: tagged moisture that entered the domain across its boundary (boundary inflow), which has no source location. In the interior: tagged moisture clipped where it would exceed the total moisture of a cell, a numerical term. |
| `gains` | Numerical term: tagged moisture created where a storage would turn negative and is reset to zero. |
| `tagged_precip` | Precipitation used in the tracking on the receptor cell: ERA5 total precipitation plus the condensation that the WAM2layers preprocessing moves to the precipitation term. |

Over 1990–2019 and all receptors, 59.8% of the tagged precipitation is attributed to evaporation inside
the domain (`e_track`) and 40.2% entered across the domain boundary (`losses` on the ring). The
interior `losses` (0.0022%) and `gains` (0.0010%) are negligible. The share attributed inside the
domain, the tracked fraction, differs between regions: above 70% over the eastern Andean slopes, the
Bolivian lowlands and the La Plata basin, below 30% over Chile south of about 36° S. Check it for your
region (Fig. A1 of the data paper) before you interpret source maps.

## What the time coordinate means

The tracking runs backward and tags the precipitation of every day. So `e_track` on day *t* is the
evaporation **of day *t*** that precipitates on the receptor on day *t* or later. Daily maps are
indexed by the day of evaporation, not by the day of rain.

- The sources of the rain of one day or one event **cannot** be separated from this store. A sum of
  `e_track` over a period is the evaporation of that period that rains on the receptor at any later
  time. It approximates the sources of the period's own rain only for periods much longer than the
  atmospheric residence time of about a week, such as a season or a year.
- Year boundaries need no special handling: evaporation of 31 December that rains in January is in the
  store of the earlier year, at its December date.
- The record is equivalent to one backward integration from 31 January 2020 to 1 January 1990.
  January 2020 was a warm-up month and is not published. Evaporation that stays in the air for more
  than about a month is not fully captured, which affects mainly the last days of December 2019. The
  rain of the first days of January 1990 that evaporated in December 1989 has no sources in the
  record.

## Receptor cells

Each `tagging_mask` index is one whole 0.25° land cell: a cell whose centre lies on land in the GLOBE
1 km land–water grid. The 25,186 receptors are ordered by descending latitude, then ascending
longitude. The aggregated stores carry the same cells as `lsm`, which is true exactly at the receptors.

- The 15° N row is not tagged, because tagged moisture on the outermost ring is removed at every step.
- 497 receptors lie outside South America: 446 in southern Central America, 51 on islands.
- Five receptors lie on the western edge of the domain, at 90° W between 13.75° N and 14.75° N. Their
  tagged moisture is removed almost at once as boundary inflow. Do not use them.

To find the receptor of a place, search `tag_lat` and `tag_lon` for the nearest cell:

```python
dist_sq = (ds.tag_lat - TARGET_LAT) ** 2 + (ds.tag_lon - TARGET_LON) ** 2
i = int(dist_sq.argmin("tagging_mask"))
```

## Chunk layout and read volumes

```
shape  : (time=365, tagging_mask=25186, latitude=301, longitude=261)
chunks : (       365,            10,           301,           261)
```

Each chunk holds one year of ten neighbouring receptors over the whole domain: 2,519 chunks per year
and variable, each 1.15 GB in memory for a leap year. A query reads every chunk it touches, whatever
part of the chunk it needs.

| Query of `e_track` | Store | Chunks read | Volume downloaded |
|---|---|---|---|
| One receptor, 30-year sum | Yearly | 1 | 321–434 MB |
| One receptor, one year by month | Monthly | 1 | 297–387 MB |
| One receptor, one day | Daily | 1 | 27–159 MB |
| One receptor, 30 years | Daily | 30 | 2.1–2.4 GB |
| La Plata basin (5,175 receptors), 30-year sums | Yearly | 86 | 37 GB |
| All receptors, one day | Daily | 2,519 | 268 GB |

So:

- Select receptors first: `ds.e_track.isel(tagging_mask=i)` reads one chunk per year.
  `ds.e_track.sel(time="2011-01-12")` alone touches every chunk of the year.
- Selecting time does not reduce the chunks read, because each chunk spans the whole year.
- Never call `.load()`, `.values` or `.compute()` before selecting receptors.
- Read many chunks in sequence or in small groups; each one is about 1 GB in memory.
- Use the aggregated stores whenever your question does not need daily values.

## Latitude is descending

`ds.latitude[0]` is +15.0 and `ds.latitude[-1]` is −60.0, so slices run from north to south:

```python
ds.sel(latitude=slice(0, -30))   # 0° down to 30° S
ds.sel(latitude=slice(-30, 0))   # wrong: empty
```

## Backward tracking only

`e_track` answers "where, inside the domain, did the evaporation that rains on this receptor come
from?". It does not answer "where does the evaporation of this cell end up?": sums of `e_track` over
receptors are not complete evaporationsheds, because precipitation over the ocean and outside the
domain is not tagged.

## `tagged_precip` as a cheap diagnostic

`tagged_precip[:, i]` is the daily precipitation of receptor `i`, about 1.5 kB per receptor and year.
Use it to find wet days, to check a period, or to divide a sum of `e_track` by the precipitation of
the same receptor.

## Debug files

WAM2layers writes debug files where the numerical limits of the flux correction are reached. They are
published with the dataset as NetCDF files (Sect. 3.2 of the data paper).

## Companion data

- `data/hybas_sa_lev02_v1c/`: HydroBASINS level-2 basins of South America, e.g. for the La Plata basin
  outline.
- [`dataset_aggregated.md`](dataset_aggregated.md): the monthly and yearly sums. Use them instead of
  the daily store whenever monthly or yearly values are enough.
