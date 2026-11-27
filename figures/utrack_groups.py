"""Fig. A4 and Table 4, step 1: UTrack moisture flows into the receptors of AguaTrack-ARCO-SA, by source group.

What it makes
  UTrack (Tuinenburg et al., 2020) gives, for each calendar month of the 2008-2017 climatology and each
  0.5 deg source cell s, the fractions of its evaporation that precipitate in each target cell t, coded as
  v = -10 ln(fraction) in one byte (255 = none). For month m the flow from s to t is
      Q_m(s, t) = E_m(s) * F_m(s, t),   F = exp(-0.1 v), renormalised so that sum_t F = 1 (their Eqs. 5-6),
  where E_m is the monthly ERA5 evaporation volume of the RECON record (De Petrillo et al., 2025). The labels
  of the 0.5 deg grid are cell centres.
  Output per month, in --out (default figures/derived/utrack/):
    month_MM.npz  flows (18, 151, 131): m3 into each target cell of 15 N-60 S, 90 W-25 W from source group g;
                  lp_src, tag_src (360, 720): m3 from each source cell into the La Plata receptors and into
                  all tagged land (area-fraction weights); raw_sum (360, 720): the sum of F before
                  renormalising; era5_e, era5_p (360, 720): the RECON evaporation and precipitation volumes
    weights.npz   the source and target weights below
  Source groups: 0 all; 1 land in the domain; 2 ocean in the domain; 3 land outside; 4 ocean outside;
  5-17 the land of the 13 countries of Table 3. Land fractions: the land mask of the dataset inside the
  domain, the ERA5 land-sea mask outside (and on the outermost ring of the domain), both averaged to 0.5 deg.
  Target weights: the area fraction of each 0.5 deg cell covered by tagged receptors (all, La Plata, each
  country).

Inputs
  --utrack-dir       utrack_climatology_0.5_MM.nc, MM = 01..12, about 10 GB each, 120 GB in all.
                     Tuinenburg, Theeuwen and Staal (2020), PANGAEA, https://doi.org/10.1594/PANGAEA.912710,
                     files at https://hs.pangaea.de/Maps/Tuinenburg-etal_2020/utrack_climatology_0.5_MM.nc
  --recon-dir        ERA5_MM_0.5_volumes_corrected.nc, MM = 01..12, 4 MB each: monthly ERA5 evaporation and
                     precipitation volumes (m3) of 2008-2017 on the UTrack grid, from the RECON record of
                     De Petrillo et al. (2025), Zenodo, https://doi.org/10.5281/zenodo.14191920, files at
                     https://zenodo.org/records/14191920/files/ERA5_MM_0.5_volumes_corrected.nc
  --lsm              era5_lsm_025.npy (utrack_make_lsm.py)
  --source-regions   the yearly source regions of every receptor: by default
                     derived/sources_by_region_yearly.nc, written by derive.py of this folder; the file of
                     the paper's own analysis, source_regions_1990_2019.npz, works too (utrack_common.py)

Usage
  python utrack_groups.py --months all --workers 16
  python utrack_groups.py --months 1                 # one month, e.g. as a check

Cost
  Reads the 120 GB of UTrack once (each file in 144 blocks of 30 x 60 source cells). On the authors'
  machine with 16 processes, 5.5-7.5 min per month, about 80 min in all. Each process holds one block of
  about 470 MB plus about 0.6 GB of work arrays: about 16 GB with 16 processes.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", HDF5_USE_FILE_LOCKING="FALSE")
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import netCDF4 as nc
import numpy as np

from utrack_common import DEFAULT as SOURCE_REGIONS, load_source_regions

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TI0, TI1 = 150, 301                     # rows of the 0.5 deg global grid: 15 N .. 60 S
TJ0, TJ1 = 540, 671                     # columns: 270 E (90 W) .. 335 E (25 W)
DOM_S = np.zeros((360, 720), bool)
DOM_S[TI0:TI1, TJ0:TJ1] = True
_cfg = {}


def coarsen_domain(field):
    """(301, 261) field on the 0.25 deg domain grid -> (151, 131) area average on 0.5 deg cells centred on the labels.
    Each 0.5 deg cell covers its centre cell fully, half of the 4 edge neighbours and a quarter of the 4 corner
    neighbours. Outer cells only see the part inside the domain; the missing part counts as 0."""
    f = np.pad(field.astype(float), 1)
    w = np.array([0.25, 0.5, 0.25])
    a = (f[:-2, :] * w[0] + f[1:-1, :] * w[1] + f[2:, :] * w[2])
    a = (a[:, :-2] * w[0] + a[:, 1:-1] * w[1] + a[:, 2:] * w[2])
    return a[::2, ::2]


def setup(source_regions, lsm_file):
    S = load_source_regions(source_regions)
    land = S["land"]
    src_c, rec_c = S["src_country"], S["rec_country"]
    tag_lat, tag_lon = S["tag_lat"], S["tag_lon"]
    ri = np.rint((15.0 - tag_lat) / 0.25).astype(int)
    rj = np.rint((tag_lon + 90.0) / 0.25).astype(int)
    # Land fraction of the source cell: global from ERA5, replaced by the land mask of the dataset inside the domain.
    lsm = np.load(lsm_file)                                       # (721, 1440), 90..-90, 0..359.75
    p = np.vstack([lsm[0], lsm, lsm[-1]])
    p = np.hstack([p[:, -1:], p, p[:, :1]])
    w = np.array([0.25, 0.5, 0.25])
    a = p[:-2] * w[0] + p[1:-1] * w[1] + p[2:] * w[2]
    a = a[:, :-2] * w[0] + a[:, 1:-1] * w[1] + a[:, 2:] * w[2]
    lf = a[:720:2, ::2]                                           # (360, 720)
    lf_era_dom = lf[TI0:TI1, TJ0:TJ1].copy()
    lf_our = coarsen_domain(land)
    # Outer ring of the domain: the 0.25 deg grid stops at the label, so only half the cell is seen; keep ERA5 there.
    lf[TI0 + 1:TI1 - 1, TJ0 + 1:TJ1 - 1] = lf_our[1:-1, 1:-1]
    print("land fraction inside domain: ours %.4f, ERA5 %.4f" % (lf_our[1:-1, 1:-1].mean(), lf_era_dom[1:-1, 1:-1].mean()), flush=True)
    # Source weights (G, 360, 720)
    G = 18
    Sw = np.zeros((G, 360, 720), np.float32)
    Sw[0] = 1
    Sw[1] = lf * DOM_S
    Sw[2] = (1 - lf) * DOM_S
    Sw[3] = lf * ~DOM_S
    Sw[4] = (1 - lf) * ~DOM_S
    for k in range(13):
        Sw[5 + k, TI0:TI1, TJ0:TJ1] = coarsen_domain(src_c == k + 1)

    # Target weights: area fraction of the 0.5 deg cell that is tagged land (all, La Plata, each country)
    def to_grid(sel):
        g = np.zeros((301, 261))
        g[ri[sel], rj[sel]] = 1
        return coarsen_domain(g)

    Wtag = to_grid(np.ones(len(ri), bool)).ravel().astype(np.float32)
    lp_sel = np.zeros(len(ri), bool)
    lp_sel[S["laplata_receptors"]] = True
    Wlp = to_grid(lp_sel).ravel().astype(np.float32)
    WC = np.stack([to_grid(rec_c == k + 1) for k in range(13)]).astype(np.float32)
    return Sw, Wtag, Wlp, WC, lf


def _init(cfg):
    _cfg.update(cfg)


def work(arg):
    m, si, sj, Eblock, Swblock, Wtag, Wlp = arg
    lut = np.exp(-0.1 * np.arange(256, dtype=np.float32))
    lut[255] = 0
    with nc.Dataset(_cfg["utrack_dir"] / f"utrack_climatology_0.5_{m:02d}.nc") as f:
        v = f["moisture_flow"]
        v.set_auto_maskandscale(False)                # the raw bytes, as stored
        a = v[si:si + 30, sj:sj + 60, :, :]
    tot = np.zeros(a.shape[:2])
    nt = (TI1 - TI0) * (TJ1 - TJ0)
    sub = np.zeros((a.shape[0] * a.shape[1], nt), np.float32)
    for i in range(a.shape[0]):
        fr = lut[a[i]]                                # (60, 360, 720)
        tot[i] = fr.sum(axis=(1, 2), dtype=np.float64)
        n = np.where(tot[i] > 0, tot[i], 1)[:, None, None]
        sub[i * a.shape[1]:(i + 1) * a.shape[1]] = (fr[:, TI0:TI1, TJ0:TJ1] / n).reshape(a.shape[1], -1)
    E = Eblock.ravel()
    Q = E[None, :] * Swblock.reshape(Swblock.shape[0], -1)            # (G, ns) m3 evaporated per group
    flows = Q.astype(np.float64) @ sub.astype(np.float64)             # (G, nt)
    lp = E * (sub.astype(np.float64) @ Wlp.astype(np.float64))
    tag = E * (sub.astype(np.float64) @ Wtag.astype(np.float64))
    return si, sj, flows, lp.reshape(Eblock.shape), tag.reshape(Eblock.shape), tot


def run_month(m, Sw, Wtag, Wlp, pool, recon_dir, out):
    t0 = time.time()
    with nc.Dataset(recon_dir / f"ERA5_{m:02d}_0.5_volumes_corrected.nc") as ds:
        E = ds["ERA5_ET"][:].filled(0.0).astype(float)
        P = ds["ERA5_TP"][:].filled(0.0).astype(float)
    args = ((m, si, sj, E[si:si + 30, sj:sj + 60], Sw[:, si:si + 30, sj:sj + 60], Wtag, Wlp)
            for si in range(0, 360, 30) for sj in range(0, 720, 60))
    flows = np.zeros((Sw.shape[0], (TI1 - TI0) * (TJ1 - TJ0)))
    lp, tag, tot = np.zeros((360, 720)), np.zeros((360, 720)), np.zeros((360, 720))
    done = 0
    for si, sj, fl, l, g, s in pool.imap_unordered(work, args):
        flows += fl
        lp[si:si + 30, sj:sj + 60] = l
        tag[si:si + 30, sj:sj + 60] = g
        tot[si:si + 30, sj:sj + 60] = s
        done += 1
        if done % 36 == 0:
            print(f"  month {m:02d}: {done}/144 blocks, {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out / f"month_{m:02d}.npz", flows=flows.reshape(Sw.shape[0], TI1 - TI0, TJ1 - TJ0), lp_src=lp,
                        tag_src=tag, raw_sum=tot, era5_e=E, era5_p=P)
    print(f"month {m:02d} done in {time.time() - t0:.0f}s; raw sum over sources {np.mean(tot[tot > 0]):.3f}; "
          f"implied P in window {flows[0].sum() / 1e12:.1f} x10^3 km3", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--months", nargs="+", default=["all"], help="'all' or month numbers 1-12")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--utrack-dir", type=Path, default=REPO / "data" / "utrack")
    p.add_argument("--recon-dir", type=Path, default=REPO / "data" / "recon")
    p.add_argument("--lsm", type=Path, default=HERE / "derived" / "utrack" / "era5_lsm_025.npy")
    p.add_argument("--source-regions", type=Path, default=SOURCE_REGIONS)
    p.add_argument("--out", type=Path, default=HERE / "derived" / "utrack")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    Sw, Wtag, Wlp, WC, lf = setup(a.source_regions, a.lsm)
    np.savez_compressed(a.out / "weights.npz", Wtag=Wtag, Wlp=Wlp, WC=WC, lf=lf, Sw=Sw)
    months = range(1, 13) if a.months == ["all"] else [int(x) for x in a.months]
    with Pool(a.workers, initializer=_init, initargs=(dict(utrack_dir=a.utrack_dir),)) as pool:
        for m in months:
            if not (a.out / f"month_{m:02d}.npz").exists():
                run_month(m, Sw, Wtag, Wlp, pool, a.recon_dir, a.out)
    print("ALL DONE", flush=True)
