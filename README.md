# AguaTrack-ARCO-SA Tutorial

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Dataset: AguaTrack-ARCO-SA](https://img.shields.io/badge/dataset-AguaTrack--ARCO--SA-yellow)](https://huggingface.co/datasets/AguaTrack/AguaTrack-ARCO-SA)
[![Dataset DOI](https://img.shields.io/badge/dataset%20DOI-10.57967%2Fhf%2F8650-blue)](https://doi.org/10.57967/hf/8650)

Companion code for the **AguaTrack-ARCO-SA** dataset: WAM2layers v3 backward moisture tracking over
South America at 0.25° and daily resolution, 1990–2019. The dataset is on Hugging Face at
[`AguaTrack/AguaTrack-ARCO-SA`](https://huggingface.co/datasets/AguaTrack/AguaTrack-ARCO-SA).

Each of the 25,186 land cells of the domain is tagged as a separate receptor. For a receptor cell,
`e_track` on day *t* holds the evaporation of day *t*, at every source cell inside the tracking domain
(90° W–25° W, 60° S–15° N), that later rains on the receptor, on that day or on a later day. Moisture
that enters across the domain boundary has no source location: it is held in `losses` on the
outermost ring of cells. Over 1990–2019 it is 40% of the tagged precipitation. See
[`docs/dataset_daily.md`](docs/dataset_daily.md) before you use the data.

![Thirty-year precipitationsheds of Manaus, Santa Cruz, São Paulo, Santiago, Buenos Aires and Viedma, 1990–2019](docs/precipitationsheds_six_cities.png)

*Thirty-year precipitationsheds, 1990–2019, of six receptor cells (red stars). Each map ranks the
source cells inside the domain from the strongest down and shows the cumulative share of the
evaporation tracked inside the domain: the dark core supplies most of the tracked rainfall. Fig. 6 of
the data paper, drawn by notebook 02.*

This repository holds:

- notebooks that show how to read the data and draw five of the figures of the data paper;
- scripts that reproduce the other figures and the tables of the paper (`figures/`);
- the code that generates the dataset: the WAM2layers configuration, the receptor list, the tracking
  of each receptor cell and the writing of the Zarr stores (`tracking/`);
- the scripts of the resolution test of Appendix A5 of the paper (`resolution_test/`);
- a helper that opens several years as one dataset (`tools/open_years.py`).

## Notebooks

| # | Story | Figure of the paper | Download | Open in Colab |
|---|---|---|---|---|
| 00 | Setup and dataset primer | — | < 0.1 GB | [open](https://colab.research.google.com/github/NTU-CompHydroMet-Lab/AguaTrack-ARCO-SA-Tutorial/blob/main/notebooks/00_setup_and_data.ipynb) |
| 01 | Moisture uptake around the Serra do Mar flood, January 2011 | Fig. 4 | 1.9 GB | [open](https://colab.research.google.com/github/NTU-CompHydroMet-Lab/AguaTrack-ARCO-SA-Tutorial/blob/main/notebooks/01_event_serra_do_mar_2011.ipynb) |
| 02 | Thirty-year precipitationsheds of six cities | Fig. 6 | 2–2.6 GB | [open](https://colab.research.google.com/github/NTU-CompHydroMet-Lab/AguaTrack-ARCO-SA-Tutorial/blob/main/notebooks/02_aerial_rivers_precipitationsheds.ipynb) |
| 03 | ENSO composites of the sources of central-south Chile | Fig. 7 | about 7 GB | [open](https://colab.research.google.com/github/NTU-CompHydroMet-Lab/AguaTrack-ARCO-SA-Tutorial/blob/main/notebooks/03_enso_composites.ipynb) |
| 04 | The central-Chile megadrought | Fig. 5 | about 10 GB | [open](https://colab.research.google.com/github/NTU-CompHydroMet-Lab/AguaTrack-ARCO-SA-Tutorial/blob/main/notebooks/04_megadrought_central_chile.ipynb) |
| 05 | Monthly precipitationsheds of Viedma, 2019 | Fig. 3 | 0.3–0.4 GB | [open](https://colab.research.google.com/github/NTU-CompHydroMet-Lab/AguaTrack-ARCO-SA-Tutorial/blob/main/notebooks/05_yearly_moisture_metrics.ipynb) |

The notebooks are saved with their outputs, so you can read the results and see the figures without
running them. Step 1 of each notebook is a configuration cell with the Hugging Face URLs and the region
and year settings. Step 2 installs the packages on Colab. The other steps read the data and draw the
figure. "Download" is the volume each notebook reads from Hugging Face; the run time depends mainly on
your connection.

## Figures and tables of the paper

| Figure or table | Where |
|---|---|
| Figs. 3–7 | the notebooks above |
| Figs. 1, 2, A1–A4, Tables 3–6 | [`figures/`](figures/README.md) |
| Fig. A5, Table A1 | [`resolution_test/`](resolution_test/README.md) |

Some of them need a pass over a whole store or data from other studies; `figures/README.md` gives
the volumes, the run times and the download sources.

## Generating the dataset

[`tracking/`](tracking/README.md) holds the code that generates the dataset on CPU: the WAM2layers
settings of the dataset, the list of receptor cells, a script that runs `wam2layers track` for one
cell at a time, and the scripts that write the daily, monthly and yearly Zarr stores with the chunks
and compression of the published ones. A rerun of two cells for December 2019 reproduces the
published values to within single-precision rounding.

## Getting started

### On Google Colab

Click an "open" link in the table of notebooks.

### Locally with `uv`

```bash
git clone https://github.com/NTU-CompHydroMet-Lab/AguaTrack-ARCO-SA-Tutorial.git
cd AguaTrack-ARCO-SA-Tutorial
uv sync
uv run --with jupyterlab jupyter lab
```

To read a local copy of the stores, replace the `hf://datasets/...` URLs in the configuration cell
with paths on disk. To pin a revision of the Hugging Face repository, write it into the URL, e.g.
`hf://datasets/AguaTrack/AguaTrack-ARCO-SA@<revision>/AguaTrack_ARCO_SA_daily/2011.zarr`; the
`revision` entry of `storage_options` is ignored by `huggingface_hub`.

## Repository layout

```
.
├── notebooks/          # Colab-runnable tutorials, Figs. 3-7 of the paper
├── figures/            # scripts for the other figures and the tables of the paper
├── tracking/           # generating the dataset: WAM2layers settings, receptors, tracking, Zarr stores
├── resolution_test/    # the resolution test of Appendix A5
├── tools/              # open_years.py and a build helper
├── docs/               # documentation of the daily and aggregated stores; the image above
├── data/               # HydroBASINS level-2 basins of South America
├── pyproject.toml      # pinned dependency versions
├── CITATION.cff
├── LICENSE
└── README.md
```

## How to cite

**Companion code**, archived on Zenodo
([DOI: `10.5281/zenodo.20036506`](https://doi.org/10.5281/zenodo.20036506)):

```bibtex
@software{aguatrack_arco_sa_tutorial_v0_2_0,
  author    = {Lin, Sung Che and Hung, Ho Tin},
  title     = {{AguaTrack-ARCO-SA Tutorial}},
  version   = {v0.2.0},
  date      = {2026-11-30},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20036506},
  url       = {https://doi.org/10.5281/zenodo.20036506},
}
```

This DOI always resolves to the latest version. Each version also has its own DOI, listed on the
Zenodo record.

**Dataset.** Cite the dataset from its Hugging Face card, which has a citation block:
[`AguaTrack/AguaTrack-ARCO-SA`](https://huggingface.co/datasets/AguaTrack/AguaTrack-ARCO-SA)
([DOI: `10.57967/hf/8650`](https://doi.org/10.57967/hf/8650)). The monthly and yearly sums at
[`AguaTrackSA/AguaTrack-ARCO-SA-Aggregated`](https://huggingface.co/datasets/AguaTrackSA/AguaTrack-ARCO-SA-Aggregated)
are derived from the daily stores; the DOI points to the daily stores.

**Data paper.** Under review in *Earth System Science Data*. The reference will be added here once it
is published.

## Licences

- **Code** in this repository: [MIT](LICENSE).
- **Data**: the AguaTrack-ARCO-SA dataset on Hugging Face is under CC BY 4.0. It is derived from
  ERA5, obtained from the [ARCO-ERA5](https://github.com/google-research/arco-era5) stores on Google
  Cloud. ERA5 is distributed by the Copernicus Climate Change Service under
  [CC BY 4.0](https://cds.climate.copernicus.eu/licences/cc-by).

## Dataset documentation

- [`docs/dataset_daily.md`](docs/dataset_daily.md): the daily stores, the meaning of the variables and
  the time coordinate, the chunk layout and how to read the data efficiently.
- [`docs/dataset_aggregated.md`](docs/dataset_aggregated.md): the monthly and yearly sums.
