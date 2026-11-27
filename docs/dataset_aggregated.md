# Dataset: AguaTrack-ARCO-SA (monthly and yearly sums)

Sums of the daily AguaTrack-ARCO-SA fields ([`dataset_daily.md`](dataset_daily.md)) over calendar months
and calendar years. The receptors, the source grid and the meaning of `tagging_mask`, `tag_lat` and
`tag_lon` are those of the daily stores; only the `time` axis changes. Read `dataset_daily.md` first:
what `e_track` means, and what it does not, holds for the sums too.

- **Distribution**:
  [`AguaTrackSA/AguaTrack-ARCO-SA-Aggregated`](https://huggingface.co/datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated)
  on Hugging Face (note the organisation, `AguaTrackSA`).
- **Layout**: two consolidated Zarr stores at the root of that repository.
  - `AguaTrack_ARCO_SA_monthly.zarr`: `time=360` (1990-01-01 … 2019-12-01)
  - `AguaTrack_ARCO_SA_yearly.zarr`: `time=30` (1990-01-01 … 2019-01-01)
- **Citation**: the stores are derived from the daily stores; cite the dataset DOI
  [`10.57967/hf/8650`](https://doi.org/10.57967/hf/8650), which points to the daily stores.

## Opening

```python
import xarray as xr

ROOT = "hf://datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated"
ds_monthly = xr.open_zarr(f"{ROOT}/AguaTrack_ARCO_SA_monthly.zarr")
ds_yearly = xr.open_zarr(f"{ROOT}/AguaTrack_ARCO_SA_yearly.zarr")
```

For a local copy, use paths on disk. To pin a revision, write it into the URL:
`hf://datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated@<revision>/...`.

## Schema

```
Dimensions:        (time: T, tagging_mask: 25186, latitude: 301, longitude: 261)
Coordinates:
  * time           (time)         datetime64[ns]    monthly: 1990-01-01 … 2019-12-01 (T=360)
                                                    yearly:  1990-01-01 … 2019-01-01 (T=30)
  * tagging_mask   (tagging_mask) int32             0 … 25185
    tag_lat        (tagging_mask) float32           latitude of each receptor cell
    tag_lon        (tagging_mask) float32           longitude of each receptor cell
  * latitude       (latitude)     float32           +15.0 -> -60.0   [DESCENDING]
  * longitude      (longitude)    float32           -90.0 -> -25.0   [ascending]
Data variables:
    e_track        (time, tagging_mask, latitude, longitude)  float32
    lsm            (latitude, longitude)                      bool
    tagged_precip  (time, tagging_mask)                       float32
```

### What is summed

- `e_track` is summed by month or year **of evaporation**: the monthly value is the evaporation of that
  month that rains on the receptor in that month or later.
- `tagged_precip` is summed by month or year **of precipitation**.
- Both are amounts over the month or year, in kg m⁻² (mm). Divide by the number of days for a daily
  mean.
- For multi-year periods the two sums cover nearly the same water, so ratios such as
  `e_track.sum() / tagged_precip.sum()` are meaningful. For one month they are only approximate.

### Differences from the daily stores

| | Daily | Aggregated |
|---|---|---|
| Number of stores | 30 (one per year) | 2 (monthly and yearly, 30 years each) |
| `time` length | 365 or 366 per store | 360 (monthly) or 30 (yearly) |
| `gains`, `losses` | included | not included |
| `lsm` | not included | `(latitude, longitude)` bool, true exactly at the 25,186 receptor cells |

Without `losses`, the boundary inflow is not in these stores. For one receptor it is about
`tagged_precip − Σ e_track` over a multi-year period, the precipitation not attributed inside the
domain.

### Chunk layout

```
yearly:  shape (30,  25186, 301, 261)   chunks (30,  100, 301, 261)
monthly: shape (360, 25186, 301, 261)   chunks (360,  10, 301, 261)
```

- Select receptors first: one receptor reads one chunk, all receptors read every chunk.
- Each chunk spans the whole `time` axis, so `ds.sel(time="2011")` does not reduce the chunks read.

## When to use them

| Query of `e_track` | Store | Chunks read | Volume downloaded |
|---|---|---|---|
| One receptor, 30-year sum | Yearly | 1 | 321–434 MB |
| One receptor, one year by month | Monthly | 1 | 297–387 MB |
| One receptor, 30 years by day | Daily | 30 | 2.1–2.4 GB |
| La Plata basin (5,175 receptors), 30-year sums | Yearly | 86 | 37 GB |

Use the aggregated stores for climatologies, seasonal composites and multi-year sums. Use the daily
stores when you need daily values or the `losses` term.

## Notes

- The months are calendar months (January, February, …), not running 30-day sums, so a composite over
  years is a mean of like calendar months.
- Select years or months with `ds.time.dt.year` and `ds.time.dt.month`. Notebook 04 shows
  `swap_dims({"time": "year"})` for an integer year axis.
