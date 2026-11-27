"""Fig. A2, step 2: the tagged-moisture budget, summed over receptors and years.

What it makes
  From the yearly reductions of closure_compute_terms.py, every term of the budget of the backward
  tracking as a percentage of the tagged precipitation, per year and for all years together:

    tagged precipitation + gains = tracked evaporation + boundary inflow (losses on the ring)
                                   + interior losses + tagged moisture still airborne

  and the per-receptor and per-source-cell totals behind Fig. A2 and the numbers quoted in Appendix A2
  (gains and interior losses per year, receptors affected, source cells that create 90 % of the gains).
  All sums are weighted by cos(latitude), the cell area on the regular 0.25 deg grid.
  The residual of a single year is not zero: tracked evaporation and losses are indexed by the day the
  water evaporated or crossed the boundary, which can precede the day it rained by days to weeks.

Inputs
  --closure-dir  {gains,losses}_{year}.npz and tagged_precip_{year}.npy (closure_compute_terms.py)
  --receptors    receptors.npz with tag_lat and tag_lon; by default the one in --closure-dir, otherwise
                 read from the daily store on Hugging Face (two small arrays)
  --tracked      optional: netCDF with num_all (time, tagging_mask), the yearly cos(lat)-weighted sum of
                 e_track over all source cells, one time step per year. It fills the "tracked" and
                 "residual" columns of the budget and is not needed for Fig. A2; without it they are nan.

Outputs, in --out (default figures/derived/closure/)
  all_years_gains.npz      gains per receptor and per source cell over all years, gains per year
  per_receptor_totals.npz  interior losses and ring terms per receptor, interior losses per year,
                           the receptors with clipping of their own (`clipped`)
  budget_{first}_{last}.txt  the printed summary

Usage
  python closure_summarise.py
  python closure_summarise.py --closure-dir derived/closure --tracked tracked_fraction_1990_2019.nc

Cost
  Reads about 30 MB of local files and takes a few seconds.
"""
import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAT = np.linspace(15.0, -60.0, 301)
LON = np.linspace(-90.0, -25.0, 261)
W = np.cos(np.deg2rad(LAT))[:, None]


def load_receptors(path, closure_dir, out):
    for f in [path, closure_dir / "receptors.npz", out / "receptors.npz"]:
        if f is not None and Path(f).exists():
            r = np.load(f)
            return r["tag_lat"].astype("float64"), r["tag_lon"].astype("float64")
    import xarray as xr
    ds = xr.open_zarr("hf://datasets/AguaTrack/AguaTrack-ARCO-SA/AguaTrack_ARCO_SA_daily/2005.zarr",
                      storage_options={"revision": "main"})
    np.savez_compressed(out / "receptors.npz", tag_lat=ds.tag_lat.values, tag_lon=ds.tag_lon.values)
    return ds.tag_lat.values.astype("float64"), ds.tag_lon.values.astype("float64")


def main(closure_dir, out, receptors, tracked_file):
    tag_lat, tag_lon = load_receptors(receptors, closure_dir, out)
    w_rec = np.cos(np.deg2rad(tag_lat))

    def load(var, year):
        f = closure_dir / f"{var}_{year}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        if "done" in z.files and not z["done"].all():
            raise SystemExit(f"{f} holds only {z['done'].sum()} receptors (a --chunks check); use a full pass")
        return z

    years = sorted(int(f.stem.split("_")[1]) for f in closure_dir.glob("gains_[12][0-9][0-9][0-9].npz"))
    if not years:
        raise SystemExit(f"no gains_YYYY.npz in {closure_dir}")
    tf = None
    if tracked_file is not None:
        import xarray as xr
        tf = xr.open_dataset(tracked_file)
    den, tracked = {}, {}
    for y in years:
        den[y] = np.load(closure_dir / f"tagged_precip_{y}.npy") * w_rec
        if tf is not None:
            sel = tf.sel(time=f"{y}-01-01")
            if "den" in tf:
                assert np.allclose(den[y].sum(), float(sel.den.sum()), rtol=1e-5)
            tracked[y] = sel.num_all.values
        else:
            tracked[y] = np.full(len(w_rec), np.nan)

    # ---- gains, every year available ------------------------------------------------
    print("GAINS (numerically gained water) as a percentage of tagged precipitation")
    print(" year |   gains %  | non-zero daily values | largest [mm/day]")
    g_rec, g_field, g_year = np.zeros_like(w_rec), np.zeros((301, 261)), []
    for y in years:
        g = load("gains", y)
        t = g["terms"]
        g_rec += t[:, :5].sum(axis=1)
        g_field += g["field"]
        g_year.append(100 * t[:, :5].sum() / den[y].sum())
        print(f" {y} | {100 * t[:, :5].sum() / den[y].sum():.3e} | {int(t[:, 5].sum()):>12} | {t[:, 6].max():.2f}")
    den_all = sum(den[y] for y in years)
    print(f" {years[0]}-{years[-1]} ({len(years)} years): gains = {100 * g_rec.sum() / den_all.sum():.3e} % of tagged precipitation")
    frac = 100 * g_rec / den_all
    q = np.quantile(frac, [0.5, 0.9, 0.99, 0.999, 1.0])
    print(f" per receptor: median {q[0]:.1e} %, p90 {q[1]:.1e} %, p99 {q[2]:.1e} %, p99.9 {q[3]:.1e} %, max {q[4]:.2f} %")
    print(f" receptors above 0.01 %: {(frac > 0.01).sum()}, above 0.1 %: {(frac > 0.1).sum()}, above 1 %: {(frac > 1).sum()} of {len(frac)}")
    gw = g_field * W
    order = np.argsort(-gw.ravel())
    cum = np.cumsum(gw.ravel()[order]) / gw.sum()
    print(f" source cells with any gain: {(gw > 0).sum()} of {gw.size}; "
          f"{np.searchsorted(cum, 0.5) + 1} cells hold 50 %, {np.searchsorted(cum, 0.9) + 1} cells hold 90 %")
    for j in order[:5]:
        a, b = divmod(j, 261)
        print(f"   lat {LAT[a]:.2f} lon {LON[b]:.2f}: {100 * gw[a, b] / gw.sum():.1f} % of all gains")

    # ---- full budget, years with losses ---------------------------------------------
    both = [y for y in years if (closure_dir / f"losses_{y}.npz").exists()]
    if both:
        print("\nBUDGET as a percentage of tagged precipitation")
        print("      year | tracked | boundary |  north   east  south   west | interior loss |   gains   | residual")
        tot = np.zeros(9)
        l_int_rec, l_field, n_int, max_int = np.zeros_like(w_rec), np.zeros((301, 261)), 0, 0.0
        ring_rec = np.zeros((len(w_rec), 4))
        clipped, uniform, yearly_int = np.zeros(len(w_rec), bool), [], {}

        def line(label, v):
            d = v[0]
            ring = v[2:6].sum()
            resid = d + v[7] - v[1] - ring - v[6]
            return (f"{label:>10} | {100 * v[1] / d:7.3f} | {100 * ring / d:8.3f} | {100 * v[2] / d:6.2f} {100 * v[5] / d:6.2f} "
                    f"{100 * v[3] / d:6.2f} {100 * v[4] / d:6.2f} | {100 * v[6] / d:13.3e} | {100 * v[7] / d:.3e} | {100 * resid / d:8.3f}")

        for y in both:
            lt = load("losses", y)
            l, g = lt["terms"], load("gains", y)["terms"]
            # An interior loss shared by every receptor does not depend on the tracked water (it comes from the
            # total moisture state); it is reported on its own and left out of the receptor counts.
            floor = l[:, 4].min()
            if floor > 0:
                uniform.append((y, floor, int((l[:, 5] > 0).sum())))
            clipped |= (l[:, 4] - floor) > 1e-9
            yearly_int[y] = 100 * l[:, 4].sum() / den[y].sum()
            v = np.array([den[y].sum(), tracked[y].sum(), *l[:, :4].sum(axis=0), l[:, 4].sum(), g[:, :5].sum(), 0.0])
            tot += v
            l_int_rec += l[:, 4]
            ring_rec += l[:, :4]
            l_field += lt["field"]
            n_int += int(l[:, 5].sum())
            max_int = max(max_int, l[:, 6].max())
            print(line(str(y), v))
        print(line(f"{both[0]}-{both[-1]}", tot))
        d_both = sum(den[y] for y in both)
        fr = 100 * l_int_rec / d_both
        n_uni = sum(n for _, _, n in uniform)
        lo, hi = min(yearly_int, key=yearly_int.get), max(yearly_int, key=yearly_int.get)
        print(f" interior losses per year: {yearly_int[lo]:.4f} % ({lo}) to {yearly_int[hi]:.4f} % ({hi})")
        print(f" interior losses: {n_int - n_uni} single-day clips in {len(both)} year(s), largest {max_int:.1f} mm/day, "
              f"at {clipped.sum()} of {len(fr)} receptors; above 0.1 % of own precipitation {(fr > 0.1).sum()}, "
              f"above 1 % {(fr > 1).sum()}, max {fr.max():.2f} % at lat {tag_lat[fr.argmax()]:.2f} lon {tag_lon[fr.argmax()]:.2f}")
        srt = np.sort(l_int_rec)[::-1]
        cum_l = np.cumsum(srt) / srt.sum()
        print(f" {np.searchsorted(cum_l, 0.5) + 1} receptors hold 50 % of the interior losses, {np.searchsorted(cum_l, 0.9) + 1} hold 90 %; "
              f"{100 * l_int_rec[tag_lon < -62].sum() / l_int_rec.sum():.1f} % at receptors west of 62 W")
        lw = l_field * W
        lw[[0, -1], :] = 0
        lw[:, [0, -1]] = 0
        own = lw[np.rint((15.0 - tag_lat) / 0.25).astype(int), np.rint((tag_lon + 90.0) / 0.25).astype(int)]
        print(f" {100 * own.sum() / lw.sum():.1f} % of the interior losses lie in a receptor's own grid cell")
        for y, floor, n in uniform:
            print(f" {y}: one loss shared by all {n} receptors, {100 * floor * len(fr) / den[y].sum():.1e} % of that year's "
                  f"tagged precipitation (independent of the tracked water; 9 August 2018 at 46.25 S, 37.25 W in the daily store)")
        np.savez_compressed(out / "per_receptor_totals.npz", years=np.array(both), den=d_both, interior=l_int_rec,
                            ring_nswe=ring_rec, gains=sum(load("gains", y)["terms"][:, :5].sum(axis=1) for y in both),
                            tracked=sum(tracked[y] for y in both), losses_field=l_field, tag_lat=tag_lat, tag_lon=tag_lon,
                            clipped=clipped, yearly_interior=np.array([yearly_int[y] for y in both]))
    np.savez_compressed(out / "all_years_gains.npz", years=np.array(years), den=den_all, gains=g_rec, gains_field=g_field,
                        tag_lat=tag_lat, tag_lon=tag_lon, yearly_gains=np.array(g_year))
    return years


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closure-dir", type=Path, default=HERE / "derived" / "closure")
    p.add_argument("--receptors", type=Path, default=None)
    p.add_argument("--tracked", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="default: --closure-dir")
    a = p.parse_args()
    out = a.out or a.closure_dir
    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        years = main(a.closure_dir, out, a.receptors, a.tracked)
    text = buf.getvalue()
    print(text, end="")
    (out / f"budget_{years[0]}_{years[-1]}.txt").write_text(text)
