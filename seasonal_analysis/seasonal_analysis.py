#!/usr/bin/env python3
"""
Seasonal analysis for the soil-sensor tamper/fault detection chapter.

Re-uses the published pipeline (soil_anomaly.py, soil_trust_v2c.py), the same injected events (same seeds,
severity 1.0) and the same detectors, and breaks false-alarm rates and event recall down by meteorological
season of the northern hemisphere (winter Dec-Feb, spring Mar-May, summer Jun-Aug, autumn Sep-Nov).

Two threshold settings are reported:
  default       thresholds calibrated on the clean validation slice (what a deployment would use)
  matched_2pct  one threshold multiplier per detector and site that gives a 2% overall false-alarm rate on the test
                period (taken from the operating curves of the main run), then split by season

Usage:
  python seasonal_analysis.py --met <metompkin.csv> --cris <crisfield.csv> --code <folder with soil_trust_v2c.py>
         --curves <operating_curves_v2.csv> --out results_seasonal
"""
import argparse, json, sys, time, zlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--met", required=True)
ap.add_argument("--cris", required=True)
ap.add_argument("--code", required=True)
ap.add_argument("--curves", required=True)
ap.add_argument("--out", default="results_seasonal")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--target-fpr", type=float, default=0.02)
a = ap.parse_args()
sys.path.insert(0, a.code)
import soil_anomaly as sa
import soil_trust_v2c as m

DETS = ["autoenc", "iforest", "hybrid", "t34_autoenc", "v2_full", "v2_plus_autoenc"]
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
ORDER = ["Winter", "Spring", "Summer", "Autumn"]
Q, K_V1, SEV, N_PER_TYPE = 0.99, 2, 1.0, 6
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()

# ---------------------------------------------------------------- setup (same as the main run)
sites = {"Metompkin": sa.load_site(a.met, ["VFMS-SP-S"]), "Crisfield": sa.load_site(a.cris)}
q_tier = 1 - (1 - Q) / 4.0
ctx, refs, urs, thr1, thr2, Ztrain = {}, {}, {}, {}, {}, []
for site, units in sites.items():
    ctx[site] = m.SiteCtx(units)
    refs[site], urs[site], thr1[site], thr2[site] = {}, {}, {}, {}
    for u in units:
        p = sa.partner_of(u, units)
        refs[site][u] = sa.UnitRef(units[u], units[p] if p else None)
        urs[site][u] = m.UnitV2(u, ctx[site], refs[site][u])
for u, df in sites["Metompkin"].items():
    p = sa.partner_of(u, sites["Metompkin"])
    Z = refs["Metompkin"][u].z(df, sites["Metompkin"][p] if p else None)
    Ztrain.append(Z.iloc[refs["Metompkin"][u].tr])
M = sa.fit_models(pd.concat(Ztrain), seed=0)
for site, units in sites.items():
    for u, df in units.items():
        p = sa.partner_of(u, units)
        r = refs[site][u]
        S = sa.score(r.z(df, units[p] if p else None).iloc[r.va], M)
        thr1[site][u] = sa.thresholds(S, Q)
        Tv = urs[site][u].tiers(df).iloc[r.va]
        th = {}
        for t in m.TIERS:
            if t == "T3_replay":
                th[t] = 0.5
            elif t == "T4_flat":
                th[t] = max(float(np.nanquantile(Tv[t], q_tier)), 1.0)
            else:
                th[t] = max(float(np.nanquantile(Tv[t], q_tier)), 1e-6)
        thr2[site][u] = th
print(f"[setup] done in {time.time() - T0:.0f}s", flush=True)

# --------------------------------------------- multipliers that give the target FPR (from the main-run curves)
C = pd.read_csv(a.curves)
C = C[C.severity == SEV]
mmatch = {}
for (site, d), g in C.groupby(["site", "det"]):
    g = g.sort_values("fpr")
    x = np.log10(g.fpr.clip(lower=1e-6).values)
    y = np.log10(g["mult"].values)
    keep = np.r_[True, np.diff(x) > 1e-9]
    mmatch[(site, d)] = float(10 ** np.interp(np.log10(a.target_fpr), x[keep], y[keep]))

# ---------------------------------------------------------------- coverage of calibration and test periods
cov = []
for site, units in sites.items():
    u0 = next(iter(units))
    df, ref = units[u0], refs[site][u0]
    idx = df.index
    cal_months = sorted(set(idx[:ref.te0].month))
    te_months = sorted(set(idx[ref.te0:].month))
    cov.append(dict(site=site, calibration_start=str(idx[0].date()), calibration_end=str(idx[ref.te0 - 1].date()),
                    test_start=str(idx[ref.te0].date()), test_end=str(idx[-1].date()),
                    calibration_days=int((idx[ref.te0 - 1] - idx[0]).days), test_days=int((idx[-1] - idx[ref.te0]).days),
                    calibration_months=",".join(map(str, cal_months)), test_months=",".join(map(str, te_months))))
pd.DataFrame(cov).to_csv(out / "seasonal_coverage.csv", index=False)

# ---------------------------------------------------------------- main loop
rows, evrows = [], []
for site, units in sites.items():
    for u, df in units.items():
        p = sa.partner_of(u, units)
        pdf = units[p] if p else None
        ref, ur = refs[site][u], urs[site][u]
        n = len(df)
        seas = np.array([SEASON[t.month] for t in df.index])
        for sd in range(a.seeds):
            seed = 1000 * sd + zlib.crc32(u.encode()) % 997
            rng = np.random.default_rng(seed)
            X, lab, events = sa.inject(df, ref.te0, ref, rng, SEV, N_PER_TYPE)
            norm, S1 = m.compute_norm(X, pdf, ref, ur, M, thr1[site][u], thr2[site][u])
            scored = norm["T1_peer"].notna().values & S1["rules"].notna().values
            guard = np.zeros(n, bool)
            for _, s, e in events:
                guard[e:e + m.GUARD] = True
            m_neg = (lab == 0) & scored & ~guard
            m_neg[:ref.te0] = False
            for d in DETS:
                for thr_name, mult in (("default", 1.0), ("matched_2pct", mmatch[(site, d)])):
                    al = m.alert_at(norm, d, mult, K_V1)
                    for s_name in ORDER:
                        mk = m_neg & (seas == s_name)
                        rows.append(dict(site=site, det=d, thr=thr_name, season=s_name,
                                         fp=int((al & mk).sum()), neg=int(mk.sum())))
                    for t, s, e in events:
                        hit = np.flatnonzero(al[s:e])
                        evrows.append(dict(site=site, det=d, thr=thr_name, season=seas[s], type=t,
                                           detected=bool(len(hit)), delay_steps=float(hit[0]) if len(hit) else np.nan))
        print(f"[{site}] {u} done, elapsed {time.time() - T0:.0f}s", flush=True)

R = pd.DataFrame(rows).groupby(["site", "det", "thr", "season"])[["fp", "neg"]].sum().reset_index()
R["fpr"] = R.fp / R.neg.replace(0, np.nan)
E = pd.DataFrame(evrows)
Eg = E.groupby(["site", "det", "thr", "season"]).agg(n_events=("detected", "size"), recall=("detected", "mean"),
                                                      median_delay_h=("delay_steps", lambda x: np.nanmedian(x) * 15 / 60 if x.notna().any() else np.nan)).reset_index()
S = R.merge(Eg, on=["site", "det", "thr", "season"], how="outer")
S["clean_days"] = S.neg / m.DAY
S = S[["site", "det", "thr", "season", "clean_days", "fp", "neg", "fpr", "n_events", "recall", "median_delay_h"]]
S["season"] = pd.Categorical(S.season, ORDER, ordered=True)
S = S.sort_values(["site", "thr", "det", "season"])
S.to_csv(out / "seasonal_summary.csv", index=False)
# overall (all seasons pooled) as a consistency check
O = R.groupby(["site", "det", "thr"])[["fp", "neg"]].sum().reset_index()
O["fpr"] = O.fp / O.neg
O = O.merge(E.groupby(["site", "det", "thr"]).detected.mean().rename("recall").reset_index(), on=["site", "det", "thr"])
O.to_csv(out / "seasonal_overall_check.csv", index=False)
json.dump({f"{k[0]}|{k[1]}": v for k, v in mmatch.items()}, open(out / "matched_multipliers.json", "w"), indent=1)
print(O[O.thr == "matched_2pct"].round(4).to_string(index=False), flush=True)

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
show = ["autoenc", "t34_autoenc", "v2_full"]


def season_fig(thr_name, fname):
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex="col")
    for j, site in enumerate(["Metompkin", "Crisfield"]):
        ne = S[(S.site == site) & (S.thr == thr_name) & (S.det == "t34_autoenc")].set_index("season").n_events
        labels = [f"{s}\n(n={int(ne.get(s, 0))})" for s in ORDER]
        w = 0.8 / len(show)
        for i, d in enumerate(show):
            g = S[(S.site == site) & (S.thr == thr_name) & (S.det == d)].set_index("season").reindex(ORDER)
            xs = np.arange(len(ORDER)) + (i - len(show) / 2 + 0.5) * w
            ax[0, j].bar(xs, g.fpr.values * 100, w, color=m.COLORS[d], label=m.LABEL[d], edgecolor="k", linewidth=0.3)
            ax[1, j].bar(xs, g.recall.values, w, color=m.COLORS[d], edgecolor="k", linewidth=0.3)
        ax[0, j].set_title(site)
        ax[1, j].set_xticks(range(len(ORDER)))
        ax[1, j].set_xticklabels(labels)
        ax[0, j].set_ylabel("false-alarm rate on clean test rows (%)")
        ax[1, j].set_ylabel("event recall")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.17)
    fig.savefig(out / f"{fname}.png", dpi=220)
    fig.savefig(out / f"{fname}.pdf")
    plt.close(fig)


season_fig("default", "fig13_seasonal_default")
season_fig("matched_2pct", "fig14_seasonal_matched")
print(f"[done] {time.time() - T0:.0f}s -> {out.resolve()}", flush=True)
