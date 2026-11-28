# Generating the dataset

The files in this folder generate the AguaTrack-ARCO-SA dataset with plain
[WAM2layers](https://github.com/WAM2layers/WAM2layers) v3.3.1 on CPU: the tracking of every receptor
cell, the daily Zarr stores, and the monthly and yearly stores. They also run the tracking for any
selected cells and period, and compare the result with the published dataset.

| File | Content |
|---|---|
| `config.yaml` | The WAM2layers settings of the dataset, with example dates |
| `receptors.csv` | The 25,186 receptor cells: `tagging_mask` index, `tag_lat`, `tag_lon` |
| `make_receptors.py` | Builds `receptors.csv` from the land mask |
| `run_receptors.py` | Runs `wam2layers track` for one receptor cell at a time, several cells in parallel |
| `write_daily_store.py` | Writes one year of the tracking output to a daily Zarr store, with the chunks and compression of the published stores |
| `write_aggregated_stores.py` | Writes the monthly and yearly stores from the daily stores |
| `check_against_dataset.py` | Compares a rerun of one cell with the published daily stores |

## How the dataset was made

Every receptor cell is tagged on its own, with the settings in `config.yaml`: backward tracking over
90° W–25° W and 60° S–15° N, a 10-min time step, the vertical-flux factor `kvf` = 3, and 22 ERA5 model
levels split into two layers at level 111. Precipitation is tagged on every day. The record is
equivalent to one backward integration from 31 January 2020, 23:00, to 1 January 1990; January 2020
is a warm-up month and is not published (Sect. 2.3 of the data paper).

Tracking is linear in the tagged precipitation, so one run per cell gives exactly what the dataset
holds for that cell.

## Steps

### 1. Install

```bash
uv sync --extra tracking      # from the repository root, or:
pip install wam2layers==3.3.1 global-land-mask==1.0.0 xarray zarr dask netcdf4 pandas pyyaml huggingface_hub
```


### 2. ERA5 and preprocessing

The dataset used hourly ERA5 at 0.25° from the [ARCO-ERA5](https://github.com/google-research/arco-era5)
stores on Google Cloud, written as one file per day and variable in the layout of `filename_template`,
and preprocessed with the ERA5 module of WAM2layers:

```bash
wam2layers preprocess era5 config.yaml
```

This writes one file per day, `{date}_fluxes_storages.nc`, to `preprocessed_data/`. For the download of
ERA5 and the preprocessing, follow the [WAM2layers repository](https://github.com/WAM2layers/WAM2layers)
and its [documentation](https://wam2layers.readthedocs.io), which list the ERA5 variables it needs. Set
the preprocessing dates to cover the tracking period.

### Receptor list

`receptors.csv` is part of the repository and is also stored in every Zarr store (`tag_lat`, `tag_lon`).
To build it again from the land mask:

```bash
python make_receptors.py --check receptors.csv     # prints "identical" for the published list
```

A receptor is a 0.25° cell whose centre lies on land in the 1 km GLOBE land mask of global-land-mask
v1.0.0, without a threshold on the land fraction. The row at 15° N is left out, because WAM2layers removes
the tagged moisture on the outermost ring of the domain (Sect. 2.4 of the data paper).

### 3. Track

Set the dates in `config.yaml`, then:

```bash
python run_receptors.py --receptors 6050 17283 --jobs 2     # two cells
python run_receptors.py --all --jobs 48                      # every cell
```

Each cell gets a folder `output/receptor_NNNNN/` with its configuration, the WAM2layers log, and one
NetCDF file per day in `daily/` (`e_track`, `losses`, `gains` and `tagged_precip` on the 301 × 261 grid
of the dataset, in kg m⁻² per day). Finished cells are skipped when the script is run again.

To find the cell of a place, take the nearest `tag_lat`, `tag_lon` in `receptors.csv`.

For the whole dataset, set the three start dates of `config.yaml` to 1 January 1990, keep its end
dates, and run every cell.

### 4. Write the daily stores

```bash
python write_daily_store.py --year 2019 --store stores/AguaTrack_ARCO_SA_daily/2019.zarr --jobs 8
```

One store per year, with `e_track`, `gains`, `losses` and `tagged_precip` of all receptor cells:
chunks of the whole year and ten receptors, Blosc compression with zstd at level 5 and bit-shuffle,
float32, as in the published stores. Each job needs about 3.5 GB of memory.

### 5. Write the monthly and yearly stores

```bash
python write_aggregated_stores.py --daily stores/AguaTrack_ARCO_SA_daily --years 1990 2019 \
    --out stores/AguaTrack_ARCO_SA_Aggregated
```

This writes `AguaTrack_ARCO_SA_monthly.zarr` and `AguaTrack_ARCO_SA_yearly.zarr`, with `e_track`,
`tagged_precip` and the receptor mask `lsm`, chunked by ten and a hundred receptors.

### 6. Compare with the dataset

```bash
python check_against_dataset.py --receptor 6050 --start 2019-12-01 --end 2019-12-31
```

This reads the same cell and days from the published daily stores on Hugging Face and prints, for each
variable, the sums, the largest difference and the correlation. Leave out the last month of the run,
which is the warm-up month.

## Choosing the dates

Tag every day, and end the backward integration (`tracking_end_date`, `tagging_end_date`) at least one
month after the last day you need. That month is the warm-up month: discard it.

- **December 2019**: with the dates in `config.yaml` the run ends at the same time as the dataset, and
  reproduces it exactly (see below).
- **Other periods**: the dataset kept integrating beyond your end date, so a run that ends one month
  after your period misses the evaporation that stays in the air for more than that month. In the
  test below this changes the monthly sums by 0.3% or less.

## Tests

Two cells, Manaus (6050, 3.00° S 60.00° W) and one in the La Plata basin (17283, 21.25° S 56.50° W),
tracked with these files on CPU, one core each, and compared with the published daily stores.

**December 2019**, run from 1 December 2019 to 31 January 2020, 23:00:

| Cell | Variable | Published sum | Rerun sum | Largest difference / largest value | Correlation |
|---|---|---|---|---|---|
| 6050 | `e_track` | 156.672 | 156.672 | 7 × 10⁻⁸ | 1 |
| 6050 | `losses` | 176.817 | 176.817 | 2 × 10⁻⁷ | 1 |
| 6050 | `tagged_precip` | 362.089 | 362.089 | 9 × 10⁻⁸ | 1 |
| 17283 | `e_track` | 270.853 | 270.855 | 1 × 10⁻⁷ | 1 |
| 17283 | `losses` | 76.396 | 76.396 | 2 × 10⁻⁷ | 1 |
| 17283 | `tagged_precip` | 454.235 | 454.235 | 7 × 10⁻⁸ | 1 |

Sums are in kg m⁻² over all grid cells and days. The differences are single-precision rounding. `gains`
is zero or about 10⁻⁴ kg m⁻² in both.

The daily, monthly and yearly stores written from this run by steps 4 and 5 have the shapes, chunks,
data types and compression of the published stores, the same coordinates and receptor mask, and the
same values for the two cells in December 2019, again to within single-precision rounding.

**June 2010**, run from 1 June to 31 July 2010, so it stops long before the dataset's integration did:

| Cell | Variable | Published sum | Rerun sum | Difference of the sums | Largest difference / largest value |
|---|---|---|---|---|---|
| 6050 | `e_track` | 87.675 | 87.677 | +0.003% | 3 × 10⁻⁷ |
| 6050 | `losses` | 44.847 | 44.847 | 0.000% | 6 × 10⁻⁷ |
| 17283 | `e_track` | 9.987 | 9.980 | −0.07% | 2 × 10⁻⁵ |
| 17283 | `losses` | 4.160 | 4.149 | −0.27% | 3 × 10⁻³ |

`tagged_precip` agrees to single-precision rounding. The rerun of the La Plata cell is slightly lower
because it misses the June evaporation that rained after 31 July.

## Cost

On one core, a cell takes about 8 s per day tracked: 8 min for the two months above, about 24 hours for
the 30 years of one cell. The whole dataset, 25,186 cells over 30 years and one month, is about 600,000
core-hours. ERA5 preprocessing comes on top.
