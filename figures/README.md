# Figures and tables of the data paper

The scripts in this folder reproduce the figures and tables of the AguaTrack-ARCO-SA data paper that
the notebooks do not draw. They read the published stores, by default straight from Hugging Face, and
the data of other studies where a comparison needs them. Run them from any folder with
`python figures/<script>.py`; every path is an option (`--help`).

| Figure or table | Scripts | Section below |
|---|---|---|
| Fig. 1, Fig. A1 | `derive.py`, `fig1_figA1.py` | Figs. 1, 2, A1, A3 and Tables 3 and 5 |
| Fig. 2, Fig. A3, Table 3 | `derive.py`, `get_link2020.py`, `derive_link.py`, `fig2.py`, `figA3.py`, `table3.py` | Figs. 1, 2, A1, A3 and Tables 3 and 5 |
| Table 5 | `derive.py`, `table5.py` | Figs. 1, 2, A1, A3 and Tables 3 and 5 |
| Fig. A2 | `closure_compute_terms.py`, `closure_summarise.py`, `closure_plot.py` | Fig. A2 |
| Fig. A4, Table 4 | `utrack_*.py` | Fig. A4 and Table 4 |
| Table 6 | `queries_table6.py` | Table 6 |
| Figs. 3–7 | the notebooks in `../notebooks/` | |
| Fig. A5, Table A1 | `../resolution_test/` | |

Intermediate files go to `derived/`, figures and tables to `output/`; git ignores both. External data
go to `../data/`, which git also ignores. Besides the packages of `pyproject.toml`, the scripts use
`requests` and `numcodecs`, which come with `regionmask` and `zarr`.

## Figs. 1, 2, A1, A3 and Tables 3 and 5

### Which script makes what

| Script | Makes | Needs |
|---|---|---|
| `derive.py` | `derived/sources_by_region_yearly.nc`, `derived/tracked_fraction_1990_2019.nc`, `derived/enso_box_monthly.nc` | the yearly and monthly sums |
| `get_link2020.py` | the Link et al. (2020) files, in `../data/Link2020/` | internet access |
| `derive_link.py` | `derived/link_v2.npz` | the Link et al. (2020) files |
| `fig1_figA1.py` | Fig. 1 and Fig. A1 | `derive.py` |
| `fig2.py` | Fig. 2 | `derive.py`, `derive_link.py` |
| `figA3.py` | Fig. A3 | `derive.py`, `derive_link.py` |
| `table3.py` | Table 3 | `derive.py`, `derive_link.py` |
| `table5.py` | Table 5 | `derive.py` |

Figures go to `output/` as PDF and PNG. Tables are printed and saved to `output/` as CSV. `common.py` holds the shared settings: data locations, grids, countries, regions and map style.

### Order

Run the scripts from any folder:

```bash
python figures/derive.py            # step 1: the yearly and monthly sums
python figures/get_link2020.py      # step 2: the Link et al. (2020) files
python figures/derive_link.py       # step 3
python figures/fig1_figA1.py        # then the figures and tables, in any order
python figures/fig2.py
python figures/figA3.py
python figures/table3.py
python figures/table5.py
```

Fig. 1, Fig. A1 and Table 5 need step 1 only.

### Data

**AguaTrack-ARCO-SA yearly and monthly sums.** `derive.py` reads them from Hugging Face ([`AguaTrackSA/AguaTrack-ARCO-SA-Aggregated`](https://huggingface.co/datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated)). If you have a local copy, pass it with `--yearly` and `--monthly`. Both the consolidated store and one store per year work. For one store per year, put `{year}` in the path:

```bash
python figures/derive.py --yearly /data/yearly/{year}_yearly_sum.zarr --monthly /data/monthly/{year}_monthly_sum.zarr
```

`python figures/derive.py --dry-run` opens the stores, reads only their small variables, and reports how much it would read.

**WAM2layers v2 of Link et al. (2020).** Needed for Fig. 2, Fig. A3 and Table 3. It is published on PANGAEA, [doi:10.1594/PANGAEA.908705](https://doi.org/10.1594/PANGAEA.908705), under CC BY 4.0, as two ZIP files: the basic dataset (`Dataset.zip`, 74.7 GB) and the inter-annual dataset (`Dataset_inter-annual.zip`, 84 MB). Only 13 files from them are needed, about 1.9 GB. `get_link2020.py` reads just these members from the server and writes them to `../data/Link2020/`, which git ignores. PANGAEA keeps some files on tape and may need a while to load them. If the script stops with a server error, run it again later; it keeps the files it already has. If you already have the ZIP files, unpack these members instead and keep their folders:

- from `Dataset.zip`: `Dataset/Further data/` (`cell_latitudes.npy`, `cell_longitudes.npy`, `considered_cells.npy`, `grid_cells_all.npy`, `A_gridcell.npy`, `Country_IDs.npy`, and `Country_boundaries/countries_final.*`), `Dataset/Matrices/Land_cell_to_grid(Era_Int_2001_2018)/Era_Int_2001_2018_matrix_yr.npy` and `Dataset/Matrices/Country_to_grid(Era_Int_2001_2018)/Country_to_Grid_2001_2018_yr(Era_Int).npy`;
- from `Dataset_inter-annual.zip`: `Dataset_inter-annual/Inter-annual raw data - P & E/P_per_year_per_month_2001_2018.npy`.

Pass the folder that holds `Dataset/` and `Dataset_inter-annual/` with `--link` if it is not `../data/Link2020/`.

**Other data.** The La Plata basin is HydroBASINS level 2, shipped in `../data/hybas_sa_lev02_v1c/`. Country borders are Natural Earth 1:50m: regionmask and Cartopy download them on first use.

**Typed-in values.** Two columns of Table 3 are typed in, as Link et al. (2020) report them: the 3D-QIBT values of Dirmeyer et al. (2009) and the WAM2layers v2 CIES. `table3.py` also recomputes the v2 CIES from the matrices as a check. They agree within 0.05 points, but Chile (1.45) rounds to 1.5, where the paper prints the published 1.4.

### Cost

| Step | Reads | Time | Memory |
|---|---|---|---|
| `derive.py`, yearly part | all 252 chunks, 96 GB compressed | 16 min at 100 MB/s, 80 min at 20 MB/s; 7 min from a local copy | about 2.5 GB per thread |
| `derive.py`, monthly part | 22 chunks, 4 GB compressed | 1 to 4 min | about 2.5 GB per thread |
| `get_link2020.py` | 1.9 GB | 20 to 30 min | small |
| `derive_link.py` | 1.9 GB, local | 1 min | 4 GB |
| each figure or table | the derived files | under 10 s | small |

`derive.py` uses 8 threads by default, which need about 20 GB of memory. Use `--workers 4` on a smaller machine. The derived files take about 100 MB.

### Notes

- All shares are area-weighted. Each source cell is weighted by the cosine of its latitude, and so is the precipitation of each receptor.
- "Land in domain" counts land evaporation inside the tracking domain only. "No source location" is the moisture that entered across the domain boundary, 100 % minus the tracked fraction.
- The yearly and monthly sums do not include `losses`. So `fig2.py` computes the share that crosses the domain boundary as 100 % minus the land and ocean shares: 24.5 % for La Plata, 2001–2018. Sect. 3.4 of the paper quotes 24.6 %, from `losses` in the daily store. Both round to the 25 % drawn in Fig. 2c.

### Checks

The outputs were checked against the revised paper, from a local copy of the stores:

- Tables 3 and 5: every value matches.
- Figs. 1, A1 and A3: identical, pixel for pixel, to the figures of the paper.
- Fig. 2: identical to the authors' original script run with the same software. The figure in the paper differs only in the smoothing of the basin outline in the three insets. The original script shows the same difference, so it comes from the software environment, not from the data.

## Fig. A2

The numerical terms of the tagged-moisture budget.

| Step | Script | Output |
|---|---|---|
| 1 | `closure_compute_terms.py` | `derived/closure/{gains,losses}_{year}.npz`, `tagged_precip_{year}.npy`, `receptors.npz` |
| 2 | `closure_summarise.py` | `derived/closure/all_years_gains.npz`, `per_receptor_totals.npz`, `budget_1990_2019.txt` |
| 3 | `closure_plot.py` | `output/FIGA2.pdf` |

```bash
python figures/closure_compute_terms.py --years 1990-2019 --workers 8
python figures/closure_summarise.py
python figures/closure_plot.py
```

**Step 1 is a full pass over `gains`, `losses` and `tagged_precip` of the daily store, 1990–2019.** Only the daily store holds `gains` and `losses`. The pass makes 151,170 requests and reads 484 GB: `losses` 471.5 GB, `gains` 12.0 GB and `tagged_precip` 0.9 GB. These sizes come from the Hugging Face API on 21 Nov 2026; `--estimate` prints them again without downloading anything. Each chunk (one year of 10 receptors) is fetched over HTTPS, decoded in memory and reduced to yearly sums, and only those sums are written to disk.

Anonymous users of Hugging Face may make 3,000 requests per 300 s, so the script sends at most `--rate` requests per second (default 8). On the authors' machine (40 processes, about 90 Mbit/s), the pass took about 15 hours: 5.5–11 min per year for `gains`, which is limited by the request rate, and 22–25 min per year for `losses`, which is limited by the download. Each process needs about 2.5 GB of memory. The script skips years whose output already exists, so an interrupted pass can be resumed. To raise the request limit, set `HF_TOKEN`.

Steps 2 and 3 take seconds. The figure uses the Carlito font (Debian and Ubuntu package `fonts-crosextra-carlito`). Without it, matplotlib uses DejaVu Sans and the text widths change slightly; `--font-dir` takes a folder that holds `Carlito-*.ttf`.

`closure_summarise.py --tracked FILE` adds the tracked-evaporation column and the residual of the budget table. The file is a netCDF with `num_all` (time, tagging_mask), the yearly sum over all source cells of `e_track` × cos(latitude). Fig. A2 does not need it.

**A quick check without the full pass:** `--chunks` computes only some receptor chunks (10 receptors each, 2519 in all). The other receptors stay NaN, and `closure_summarise.py` refuses such files.

```bash
python figures/closure_compute_terms.py --years 2005 --chunks 0 294 1250 1856 2518 --out /tmp/closure_check
```

This reads about 60 MB and takes about a minute.

## Fig. A4 and Table 4

The comparison with UTrack.

| Step | Script | Output |
|---|---|---|
| 0 | `utrack_make_lsm.py` | `derived/utrack/era5_lsm_025.npy`: the ERA5 land-sea mask, global, 0.25° |
| 1 | `utrack_groups.py` | `derived/utrack/month_MM.npz`, `weights.npz`: UTrack flows into the receptors, by source group |
| 2 | `utrack_compare.py` | `derived/utrack/comparison.npz`, `comparison.md` (also the numbers quoted in Sect. 3.4) |
| 3 | `utrack_table.py` | `output/table4_utrack.tex`: the rows of Table 4 |
| 4 | `utrack_plot.py` | `output/FIGA4.pdf` |

```bash
python figures/utrack_make_lsm.py
python figures/utrack_groups.py --months all --workers 16
python figures/utrack_compare.py
python figures/utrack_table.py
python figures/utrack_plot.py
```

### External data

- **UTrack** (Tuinenburg, Theeuwen and Staal, 2020, *ESSD* 12, 3177–3188, https://doi.org/10.5194/essd-12-3177-2020). The data are the monthly climatologies at 0.5°, 2008–2017, on PANGAEA (https://doi.org/10.1594/PANGAEA.912710, CC BY 4.0). There are 12 files of about 10 GB each, 120 GB in all. Put them in `data/utrack/` or pass `--utrack-dir`:
  ```bash
  mkdir -p data/utrack && cd data/utrack
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    curl -L -O https://hs.pangaea.de/Maps/Tuinenburg-etal_2020/utrack_climatology_0.5_$m.nc
  done
  ```
- **RECON** (De Petrillo, Monaco, Tuninetti, Staal and Laio, 2025, *Scientific Data*, https://doi.org/10.1038/s41597-025-04964-3). The data are the monthly ERA5 evaporation and precipitation volumes of 2008–2017 on the UTrack grid, on Zenodo (https://doi.org/10.5281/zenodo.14191920). There are 12 files of 4 MB each. Only the `ERA5_MM_0.5_volumes_corrected.nc` files are used, not the RECON flows. Put them in `data/recon/` or pass `--recon-dir`:
  ```bash
  mkdir -p data/recon && cd data/recon
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    curl -L -o ERA5_${m}_0.5_volumes_corrected.nc \
      "https://zenodo.org/records/14191920/files/ERA5_${m}_0.5_volumes_corrected.nc?download=1"
  done
  ```
- **ERA5 land-sea mask.** `utrack_make_lsm.py` reads one field (0.8 MB) of `land_sea_mask` from the public ARCO-ERA5 store on Google Cloud (https://github.com/google-research/arco-era5). This is the same source as the forcing of the dataset. The mask does not change in time. The file used for the paper equals this field value for value.
- **Source regions of this dataset.** By default the scripts read `derived/sources_by_region_yearly.nc`, written by `derive.py` of this folder. The file of the paper's own analysis, `source_regions_1990_2019.npz`, can be given with `--source-regions` instead (`utrack_common.py` reads both).
- **La Plata basin.** HydroBASINS level 2, Pfafstetter code 64, shipped in `data/hybas_sa_lev02_v1c/`.

### Method and cost

UTrack stores, for each 0.5° source cell, the fractions of its evaporation that precipitate in every target cell. `utrack_groups.py` renormalises them so that they sum to one and multiplies them by the monthly ERA5 evaporation of RECON. It then sums them into the target cells of the domain, by source group: land and ocean inside and outside the domain, and the land of each of the 13 countries. Inside the domain, the land fraction comes from the land mask of the dataset, and outside from the ERA5 mask.

UTrack shares are divided by the precipitation that UTrack and ERA5 evaporation imply. This dataset is the area-weighted sum of 2008–2017.

Step 1 reads the 120 GB of UTrack once. With 16 processes it takes 5.5–7.5 min per month, about 80 min in all, and about 16 GB of memory. The other steps take seconds to a minute.

## Table 6

The read volume of representative queries.

```bash
python figures/queries_table6.py --sizes-only   # all six rows from the chunk sizes; no data downloaded
python figures/queries_table6.py --rows 3       # run one query row for real (3 chunks, 278 MB)
python figures/queries_table6.py                # run rows 1-4 for real (69 chunks, 7.0 GB)
```

Rows 1–4 open the published stores with Xarray over `hf://` and compute the query with four parallel reads, as a user would on a laptop. Rows 5 and 6 are arithmetic from the chunk sizes:

- row 5: the yearly-store chunks that hold one of the 5,175 La Plata receptors;
- row 6: all `e_track` chunks of one year of the daily store (2000).

Every volume is the size of the chunks touched, listed by the Hugging Face API, so it does not depend on the network. The script also prints the time of each query, which depends mainly on the connection.

## Checks of Figs. A2, A4 and Tables 4 and 6, made on 21 Nov 2026

The checks below used the paper's own intermediate files (Fig. A2 and Table 4) and small parts of the public data.

- **Fig. A2.** `closure_compute_terms.py` on five receptor chunks of 2005 (46 receptors) gave the same values, bit for bit, as the full pass used for the paper. These chunks include the receptors with the year's largest interior losses and gains. The `tagged_precip` of all receptors also matched. `closure_summarise.py` on the paper's yearly files reproduces its budget table and summary files exactly. `closure_plot.py` reproduces the original plotting script pixel for pixel. Against the PDF in the manuscript, the only difference is a one-pixel shift of the grey country borders in panel (c).
- **Fig. A4 and Table 4.**
  - `utrack_make_lsm.py` gives the paper's mask exactly.
  - `utrack_groups.py` for January reproduces the paper's file exactly, except the flows, which differ by at most 2.4 × 10⁻¹⁵ (relative) because blocks are summed in a different order.
  - From the paper's monthly files, `utrack_compare.py`, `utrack_table.py` and `utrack_plot.py` give the paper's comparison and all 15 rows of Table 4 exactly. The figure is identical pixel for pixel to `FIGA4.pdf` at 200 dpi.
- **Table 6.** `--sizes-only` gives all six rows of the table. Row 3 was also run for real.
