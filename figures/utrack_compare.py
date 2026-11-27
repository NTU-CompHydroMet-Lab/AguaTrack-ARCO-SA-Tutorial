"""Fig. A4 and Table 4, step 2: UTrack against this dataset, 2008-2017.

What it makes
  TES, CIES, the split between land and ocean inside and outside the domain, the La Plata source field and
  the fate of the evaporation from South American land, for UTrack and for this dataset. All shares in percent.
    UTrack shares are divided by P = sum over sources of E * F, the precipitation implied by UTrack and the
    ERA5 evaporation; P_e, the ERA5 precipitation of the same cells (RECON), is the alternative denominator.
    This dataset: area-weighted (cos latitude) sums of the yearly source regions over 2008-2017.
  Outputs, in --out (default figures/derived/utrack/):
    comparison.md   the table and the numbers quoted in Sect. 3.4 and Appendix A4
    comparison.npz  rows per country, the 0.5 deg La Plata source fields of both, the UTrack flows,
                    the ERA5 precipitation of the window and the target weights

Inputs
  --utrack-derived   month_MM.npz and weights.npz (utrack_groups.py)
  --source-regions   the yearly source regions of every receptor: by default
                     derived/sources_by_region_yearly.nc, written by derive.py of this folder; the file of
                     the paper's own analysis, source_regions_1990_2019.npz, works too (utrack_common.py)

Usage
  python utrack_compare.py

Cost
  Reads about 230 MB of local files; under a minute.
"""
import argparse
from pathlib import Path

import numpy as np

from utrack_common import DEFAULT as SOURCE_REGIONS, load_source_regions

HERE = Path(__file__).resolve().parent
TI0, TI1, TJ0, TJ1 = 150, 301, 540, 671


def main(H, S, out):
    files = sorted(H.glob("month_*.npz"))
    print("months available:", len(files))
    W = np.load(H / "weights.npz")
    WC, Wlp, Wtag, Sw = W["WC"], W["Wlp"].reshape(151, 131), W["Wtag"].reshape(151, 131), W["Sw"]
    fl, lps, tags, E, Pe = 0, 0, 0, 0, 0
    for f in files:
        z = np.load(f)
        fl = fl + z["flows"]
        lps = lps + z["lp_src"]
        tags = tags + z["tag_src"]
        E = E + z["era5_e"]
        Pe = Pe + z["era5_p"]
    Pe_win = Pe[TI0:TI1, TJ0:TJ1]
    countries = list(S["countries"])
    years = S["years"]
    sel = (years >= 2008) & (years <= 2017)
    w_rec = np.cos(np.deg2rad(S["tag_lat"]))
    reg = S["regions"][sel].sum(axis=0)
    den = (S["tagged_precip"][sel] * w_rec).sum(axis=0)
    land_in, ocean = reg[:, :14].sum(axis=1), reg[:, 14]
    rc = S["rec_country"]

    def ut_shares(wt):
        p = (wt * fl[0]).sum()
        return dict(P=p, Pe=(wt * Pe_win).sum(), land_all=100 * (wt * (fl[1] + fl[3])).sum() / p, land_dom=100 * (wt * fl[1]).sum() / p,
                    ocean_dom=100 * (wt * fl[2]).sum() / p, land_out=100 * (wt * fl[3]).sum() / p, ocean_out=100 * (wt * fl[4]).sum() / p)

    rows = []
    for k, n in enumerate(countries):
        m = rc == k + 1
        u = ut_shares(WC[k])
        r = dict(country=n, ut_tes_all=u["land_all"], ut_tes_dom=u["land_dom"], ours=100 * land_in[m].sum() / den[m].sum(),
                 ut_cies=100 * (WC[k] * fl[5 + k]).sum() / u["P"], ours_cies=100 * reg[m, k].sum() / den[m].sum(),
                 ut_ocean=u["ocean_dom"], ours_ocean=100 * ocean[m].sum() / den[m].sum(), ut_out=u["land_out"] + u["ocean_out"],
                 ours_out=100 - 100 * (land_in[m].sum() + ocean[m].sum()) / den[m].sum(), p_ratio=u["P"] / u["Pe"],
                 ut_tes_all_pe=100 * (WC[k] * (fl[1] + fl[3])).sum() / u["Pe"], ut_tes_dom_pe=100 * (WC[k] * fl[1]).sum() / u["Pe"])
        r["dom"] = r["ut_tes_all"] - r["ut_tes_dom"]
        r["rem"] = r["ut_tes_dom"] - r["ours"]
        rows.append(r)

    txt = [f"# UTrack versus this dataset, 2008-2017 ({len(files)} months of UTrack)", "",
           "| Country | UTrack TES, all land | UTrack TES, land in our domain | domain effect | this dataset | remainder | UTrack CIES | this dataset CIES | UTrack ocean in domain | ours ocean in domain | UTrack source outside domain | ours no source | UTrack P / ERA5 P | UTrack TES all land / ERA5 P |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        txt.append(f"| {r['country']} | {r['ut_tes_all']:.1f} | {r['ut_tes_dom']:.1f} | {r['dom']:.1f} | {r['ours']:.1f} | {r['rem']:+.1f} | {r['ut_cies']:.1f} | {r['ours_cies']:.1f} | "
                   f"{r['ut_ocean']:.1f} | {r['ours_ocean']:.1f} | {r['ut_out']:.1f} | {r['ours_out']:.1f} | {r['p_ratio']:.2f} | {r['ut_tes_all_pe']:.1f} |")
    a = np.array([[r["ut_tes_dom"], r["ours"], r["ut_cies"], r["ours_cies"], r["ut_out"], r["ours_out"]] for r in rows])
    txt += ["", f"Across the 13 countries: r(TES in domain) = {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.3f}, RMS difference {np.sqrt(np.mean((a[:, 0] - a[:, 1]) ** 2)):.1f}; "
            f"r(CIES) = {np.corrcoef(a[:, 2], a[:, 3])[0, 1]:.3f}, RMS {np.sqrt(np.mean((a[:, 2] - a[:, 3]) ** 2)):.1f}; "
            f"r(outside share) = {np.corrcoef(a[:, 4], a[:, 5])[0, 1]:.3f}, RMS {np.sqrt(np.mean((a[:, 4] - a[:, 5]) ** 2)):.1f}"]

    # All tagged land and La Plata
    all_u = ut_shares(Wtag)
    d = den.sum()
    txt += ["", "All tagged land:", f"  UTrack land in domain {all_u['land_dom']:.1f}, ocean in domain {all_u['ocean_dom']:.1f}, land outside {all_u['land_out']:.1f}, ocean outside {all_u['ocean_out']:.1f}; P/ERA5 P {all_u['P'] / all_u['Pe']:.2f}",
            f"  This dataset land {100 * land_in.sum() / d:.1f}, ocean {100 * ocean.sum() / d:.1f}, no source {100 - 100 * (land_in.sum() + ocean.sum()) / d:.1f}"]
    lp = S["laplata_receptors"]
    u = ut_shares(Wlp)
    dl = den[lp].sum()
    txt += ["", "La Plata:", f"  UTrack land in domain {u['land_dom']:.1f}, ocean in domain {u['ocean_dom']:.1f}, land outside {u['land_out']:.1f}, ocean outside {u['ocean_out']:.1f}; TES all land {u['land_all']:.1f}; P/ERA5 P {u['P'] / u['Pe']:.2f}",
            f"  This dataset land {100 * land_in[lp].sum() / dl:.1f}, ocean {100 * ocean[lp].sum() / dl:.1f}, no source {100 - 100 * (land_in[lp].sum() + ocean[lp].sum()) / dl:.1f}"]

    # La Plata source field on 0.5 degrees
    R = 6371e3
    LAT025 = 15.0 - 0.25 * np.arange(301)
    A025 = (R * np.deg2rad(0.25)) ** 2 * np.cos(np.deg2rad(LAT025))[:, None]
    ours_mm = S["laplata_field"][sel].sum(axis=0) / sel.sum()           # mm per year on the source cell, summed over the receptors
    ours_vol = ours_mm / 1000 * A025                                   # m3 per year per 0.25 deg source cell
    f = np.pad(ours_vol, 1)
    w = np.array([0.5, 1.0, 0.5])
    c = f[:-2] * w[0] + f[1:-1] * w[1] + f[2:] * w[2]
    c = c[:, :-2] * w[0] + c[:, 1:-1] * w[1] + c[:, 2:] * w[2]
    ours_05 = c[::2, ::2]                                              # (151, 131) m3 per year per 0.5 deg cell
    ut_05 = lps[TI0:TI1, TJ0:TJ1] * (12 / len(files))
    inner = np.zeros((151, 131), bool)
    inner[1:-1, 1:-1] = True
    x, y = ours_05[inner], ut_05[inner]
    txt += [f"  La Plata source field inside the domain, 0.5 deg: spatial r = {np.corrcoef(x, y)[0, 1]:.3f}; this dataset total {x.sum() / 1e12:.2f} x10^3 km3/yr, UTrack {y.sum() / 1e12:.2f}"]
    txt += [f"  normalised by own total, half of the difference field in absolute value (overlap measure): {100 * 0.5 * np.abs(x / x.sum() - y / y.sum()).sum():.1f}%"]

    # Fate of evaporation from South American land
    la_sa = Sw[5:18].sum(axis=0)                                      # land fraction of the 13 countries
    ev = (E * la_sa).sum()
    to_tag = (tags * la_sa).sum()
    txt += ["", f"Fate of evaporation from the land of the 13 countries: {100 * to_tag / ev:.1f}% rains on tagged land inside the domain, {100 - 100 * to_tag / ev:.1f}% over the ocean or outside the domain (UTrack, {len(files)} months)."]
    txt = "\n".join(txt)
    (out / "comparison.md").write_text(txt + "\n")
    print(txt)
    np.savez_compressed(out / "comparison.npz", rows=np.array([[r[k] for k in r if k != "country"] for r in rows]),
                        keys=np.array([k for k in rows[0] if k != "country"]), countries=np.array(countries), ours_05=ours_05,
                        ut_05=ut_05, ut_flows=fl, Wtag=Wtag, Wlp=Wlp, era5_p_window=Pe_win, files=len(files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--utrack-derived", type=Path, default=HERE / "derived" / "utrack")
    p.add_argument("--source-regions", type=Path, default=SOURCE_REGIONS)
    p.add_argument("--out", type=Path, default=None, help="default: --utrack-derived")
    a = p.parse_args()
    out = a.out or a.utrack_derived
    out.mkdir(parents=True, exist_ok=True)
    main(a.utrack_derived, load_source_regions(a.source_regions), out)
