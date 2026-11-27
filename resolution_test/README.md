# Resolution test

How much do the moisture sources of AguaTrack-ARCO-SA change when WAM2layers v3 is forced with ERA5 at a coarser resolution, with everything else unchanged? This folder holds the scripts of the test in Appendix A5 of the paper, made during its review.

## What the test does

1. **Coarsen the input.** The WAM2layers-preprocessed ERA5 input of the dataset, 0.25° and hourly, is cut to the domain and block-averaged to 0.5°, 1° and 1.5°:
   - storages, evaporation and precipitation with cell-area weights, which keeps their totals;
   - layer fluxes as plain means, because they are given per metre of cell edge.
2. **Track every receptor cell separately**, as in the dataset. Each cell is one run of upstream WAM2layers v3.3.1 with the settings of the dataset: 10-min time step, kvf 3, backward, the same 22 model levels.
3. **Sum the cells into regions** and compare them with the published dataset. Each cell is weighted by the share of its area covered by the region's 0.25° receptor cells. Tracking is linear in the tagged precipitation, so the sum equals tagging the region at once, apart from the numerical terms, which stay below 0.03% of the precipitation.

The domain is the published one trimmed to whole 1.5° blocks: 14.875° N to 60.125° S, 90.875° W to 24.875° W.

## Scripts

| Step | Script | Output in the working folder |
|---|---|---|
| 1 | `coarsen_inputs.py` | `input/{grid}/`, one file per day |
| 2 | `make_masks.py` | `masks/{grid}/grid.nc`: cell areas, land fractions, receptor regions |
| 3 | `run_cells.py` | `cells/{period}/{grid}/cell_NNNNN.nc`: yearly sums of each cell run |
| 4 | `compare.py` | `results/{period}/`: `summary.md`, `metrics.csv`, `fields_{grid}.nc` |
| 5 | `plot_resolution.py` | `results/{period}/`: the figures, among them Fig. A5 (`resolution_2001-2018_maps_1p50deg`) |
| 6 | `make_table.py` | prints the rows of Table A1 |

`common.py` holds the paths, grids, regions, periods and WAM2layers settings. Its paths, which every script also takes on the command line, are:
- `GLOBAL_INPUT`, the 0.25° preprocessed ERA5 input, by default `../tracking/preprocessed_data`, where `wam2layers preprocess era5 ../tracking/config.yaml` writes it. It must cover 14.75° N to 60° S and 90.75° W to 25° W: the published domain and three more columns in the west.
- `WORK`, the working folder, by default `work/`;
- `YEARLY_STORE`, the published yearly sums, by default the consolidated store on Hugging Face.

## Running it

```bash
pip install wam2layers==3.3.1 xarray netcdf4 dask zarr pandas pyyaml regionmask shapely pyshp huggingface_hub \
            cartopy cmcrameri matplotlib
python coarsen_inputs.py --period 2001-2018 --workers 16
python make_masks.py
python run_cells.py --period 2001-2018 --resolution 1.5 --jobs 48     # and --resolution 1.0, 0.5
python compare.py --period 2001-2018 --resolutions 1.5 1.0 0.5
python plot_resolution.py --period 2001-2018
python make_table.py
```

`compare.py` reads the published reference once, from the whole yearly store (237 GB uncompressed), and keeps it in `work/reference/`.

## Cost

Each cell run uses one CPU core. A 1.5° cell takes about 107 s per month tracked. A cell takes about 2.25 times as long at 1° and 9 times as long at 0.5°.

| Grid | Cells | Core-hours, 2010 | Core-hours, 2001–2018 |
|---|---|---|---|
| 1.5° | 804 | about 330 | about 5,000 |
| 1° | 1,711 | about 1,600 | about 25,000 |
| 0.5° | 6,527 | about 24,000 | about 380,000 |

## Checking one result of the paper

`--region` runs only the cells of one region, and `compare.py` reports the regions whose cells are all complete. Uruguay at 1.5° has 16 cells and takes about 6 hours on 16 cores:

```bash
python run_cells.py --period 2001-2018 --resolution 1.5 --region uruguay --jobs 16
python compare.py --period 2001-2018 --resolutions 1.5 --regions uruguay
```

The reported values are TES 53.38%, CIES 2.52% and tracked fraction 75.63%. In the dataset, at 0.25°, they are 56.63%, 2.52% and 79.13%. We ran this check with these scripts on 16 cores: it took 6.1 hours and reproduced the reported values.
