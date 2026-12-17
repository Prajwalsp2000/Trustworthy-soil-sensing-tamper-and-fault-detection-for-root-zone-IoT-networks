#!/usr/bin/env python3
"""
Extra analyses for the full chapter (reviewers asked for statistical reliability, leakage-free cross-farm
validation and a justification of detection latency).

1. Cross-farm validation in BOTH directions (train on Metompkin / test on Crisfield, and the reverse). In every
   direction the learned models are fitted only on the training slice of the training farm; per-sensor
   normalisation and alarm thresholds of each farm come only from that farm's own earlier data.
2. Event recall at fixed realised false-alarm rates (1, 2, 4 %) with 95 % bootstrap confidence intervals
   (cluster bootstrap over sensor-seed runs, and event-level bootstrap), paired differences between designs,
   and seed-to-seed spread.
3. Detection latency by event type at default thresholds.

Usage:
  python extra_analyses.py --met <csv> --cris <csv> --code <folder with soil_trust_v2c.py> \
         --curves <operating_curves_v2.csv from the main run> --out results_extra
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
ap.add_argument("--out", default="results_extra")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
sys.path.insert(0, a.code)
import soil_anomaly as sa
import soil_trust_v2c as m

DETS = ["autoenc", "iforest", "hybrid", "t34_autoenc", "v2_full", "v2_plus_autoenc"]
TARGETS = [0.01, 0.02, 0.04]
Q, K_V1, SEV, NPT = 0.99, 2, 1.0, 6
MGRID = [float(x) for x in np.geomspace(0.3, 8.0, 20)]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
sites = {"Metompkin": sa.load_site(a.met, ["VFMS-SP-S"]), "Crisfield": sa.load_site(a.cris)}


def build(train_site):
    q_tier = 1 - (1 - Q) / 4.0
    ctx, refs, urs, thr1, thr2, Zt = {}, {}, {}, {}, {}, []
    for site, units in sites.items():
        ctx[site] = m.SiteCtx(units)
        refs[site], urs[site], thr1[site], thr2[site] = {}, {}, {}, {}
        for u in units:
            p = sa.partner_of(u, units)
            refs[site][u] = sa.UnitRef(units[u], units[p] if p else None)
            urs[site][u] = m.UnitV2(u, ctx[site], refs[site][u])
    for u, df in sites[train_site].items():
        p = sa.partner_of(u, sites[train_site])
        Z = refs[train_site][u].z(df, sites[train_site][p] if p else None)
        Zt.append(Z.iloc[refs[train_site][u].tr])           # TRAINING SLICE OF THE TRAINING FARM ONLY
    M = sa.fit_models(pd.concat(Zt), seed=0)
    for site, units in sites.items():
        for u, df in units.items():
            p = sa.partner_of(u, units)
            r = refs[site][u]
            S = sa.score(r.z(df, units[p] if p else None).iloc[r.va], M)    # VALIDATION SLICE OF THE SAME FARM
            thr1[site][u] = sa.thresholds(S, Q)
            Tv = urs[site][u].tiers(df).iloc[r.va]
            th = {}
            for t in m.TIERS:
                th[t] = (0.5 if t == "T3_replay" else
                         max(float(np.nanquantile(Tv[t], q_tier)), 1.0) if t == "T4_flat" else
                         max(float(np.nanquantile(Tv[t], q_tier)), 1e-6))
            thr2[site][u] = th
    return ctx, refs, urs, thr1, thr2, M


def runs(env):
    """Yield (site, unit, seed, norm, events, m_neg, seas) for every sensor unit and seed."""
    ctx, refs, urs, thr1, thr2, M = env
    for site, units in sites.items():
        for u, df in units.items():
            p = sa.partner_of(u, units)
            pdf = units[p] if p else None
            ref, ur = refs[site][u], urs[site][u]
            n = len(df)
            for sd in range(a.seeds):
                seed = 1000 * sd + zlib.crc32(u.encode()) % 997
                rng = np.random.default_rng(seed)
                X, lab, events = sa.inject(df, ref.te0, ref, rng, SEV, NPT)
                norm, S1 = m.compute_norm(X, pdf, ref, ur, M, thr1[site][u], thr2[site][u])
                scored = norm["T1_peer"].notna().values & S1["rules"].notna().values
                guard = np.zeros(n, bool)
                for _, s, e in events:
                    guard[e:e + m.GUARD] = True
                m_neg = (lab == 0) & scored & ~guard
                m_neg[:ref.te0] = False
                yield site, u, sd, norm, events, m_neg


def interp_mult(C, site, d, target):
    g = C[(C.site == site) & (C.det == d)].sort_values("fpr")
    x = np.log10(g.fpr.clip(lower=1e-6).values)
    y = np.log10(g["mult"].values)
    keep = np.r_[True, np.diff(x) > 1e-9]
    return float(10 ** np.interp(np.log10(target), x[keep], y[keep]))


# ------------------------------------------------------------------ directions
curves_fwd = pd.read_csv(a.curves)
curves_fwd = curves_fwd[curves_fwd.severity == SEV]
directions = {"Metompkin->Crisfield": "Metompkin", "Crisfield->Metompkin": "Crisfield"}
env_cache = {}
mm = {}                      # (direction, site, det, target) -> multiplier
for dirn, tr in directions.items():
    env_cache[dirn] = build(tr)
    print(f"[{dirn}] models fitted, {time.time() - T0:.0f}s", flush=True)
    if dirn == "Metompkin->Crisfield":
        C = curves_fwd
    else:                    # pass 1: operating curves for the reverse direction
        acc = {}
        for site, u, sd, norm, events, m_neg in runs(env_cache[dirn]):
            for d in DETS:
                for mult in MGRID:
                    al = m.alert_at(norm, d, mult, K_V1)
                    k = (site, d, mult)
                    v = acc.setdefault(k, [0, 0, 0, 0])
                    v[0] += int((al & m_neg).sum())
                    v[1] += int(m_neg.sum())
                    v[2] += len(events)
                    v[3] += int(sum(al[s:e].any() for _, s, e in events))
            print(f"  curves {site} {u} seed {sd} {time.time() - T0:.0f}s", flush=True)
        C = pd.DataFrame([dict(site=k[0], det=k[1], mult=k[2], fpr=v[0] / v[1], event_recall=v[3] / v[2])
                          for k, v in acc.items()])
        C.to_csv(out / "operating_curves_reverse.csv", index=False)
    for site in sites:
        for d in DETS:
            for tg in TARGETS:
                mm[(dirn, site, d, tg)] = interp_mult(C, site, d, tg)

# ------------------------------------------------------------------ pass 2: per-event records
settings = ["default"] + [f"fpr{int(t * 100)}" for t in TARGETS]
ev, fa = [], []
for dirn in directions:
    for site, u, sd, norm, events, m_neg in runs(env_cache[dirn]):
        cl = f"{site}|{u}|{sd}"
        for d in DETS:
            for st in settings:
                mult = 1.0 if st == "default" else mm[(dirn, site, d, int(st[3:]) / 100)]
                al = m.alert_at(norm, d, mult, K_V1)
                fa.append(dict(direction=dirn, site=site, det=d, setting=st, cluster=cl,
                               fp=int((al & m_neg).sum()), neg=int(m_neg.sum())))
                for i, (t, s, e) in enumerate(events):
                    hit = np.flatnonzero(al[s:e])
                    ev.append(dict(direction=dirn, site=site, det=d, setting=st, cluster=cl, seed=sd, unit=u,
                                   ev_id=i, type=t, detected=bool(len(hit)),
                                   delay_h=float(hit[0]) * 15 / 60 if len(hit) else np.nan))
        print(f"  pass2 {dirn} {site} {u} seed {sd} {time.time() - T0:.0f}s", flush=True)
EV, FA = pd.DataFrame(ev), pd.DataFrame(fa)
EV.to_csv(out / "event_records.csv", index=False)
json.dump({"|".join(map(str, k)): v for k, v in mm.items()}, open(out / "multipliers.json", "w"), indent=1)

# ------------------------------------------------------------------ statistics
rng = np.random.default_rng(12345)


def cluster_tables(g):
    """Per-cluster (event count, detected count) arrays in a fixed cluster order."""
    t = g.groupby("cluster").detected.agg(["size", "sum"])
    return t


def boot_ci(n_c, k_c, idx):
    r = k_c[idx].sum(axis=1) / n_c[idx].sum(axis=1)
    return np.percentile(r, [2.5, 97.5])


rows_ci, rows_diff = [], []
for dirn in directions:
    for site in sites:
        for st in settings[1:]:
            sub = EV[(EV.direction == dirn) & (EV.site == site) & (EV.setting == st)]
            clusters = sorted(sub.cluster.unique())
            tabs = {d: sub[sub.det == d].groupby("cluster").detected.agg(["size", "sum"]).reindex(clusters) for d in DETS}
            n_c = tabs[DETS[0]]["size"].values.astype(float)
            idx_c = rng.integers(0, len(clusters), size=(a.boot, len(clusters)))
            # event-level bootstrap on the pooled event vector (same event order for every detector)
            flags = {d: sub[sub.det == d].sort_values(["cluster", "ev_id"]).detected.values.astype(float) for d in DETS}
            nev = len(flags[DETS[0]])
            idx_e = rng.integers(0, nev, size=(a.boot, nev))
            for d in DETS:
                k_c = tabs[d]["sum"].values.astype(float)
                lo_c, hi_c = boot_ci(n_c, k_c, idx_c)
                r_e = flags[d][idx_e].mean(axis=1)
                lo_e, hi_e = np.percentile(r_e, [2.5, 97.5])
                per_seed = sub[sub.det == d].groupby("seed").detected.mean()
                rows_ci.append(dict(direction=dirn, site=site, target_fpr=int(st[3:]) / 100, det=d,
                                    events=nev, recall=float(flags[d].mean()), ci_cluster_lo=lo_c, ci_cluster_hi=hi_c,
                                    ci_event_lo=lo_e, ci_event_hi=hi_e, seed_mean=per_seed.mean(), seed_sd=per_seed.std()))
            for a_, b_ in [("t34_autoenc", "autoenc"), ("t34_autoenc", "iforest"), ("t34_autoenc", "v2_full"),
                           ("v2_plus_autoenc", "t34_autoenc"), ("v2_full", "autoenc")]:
                kd = tabs[a_]["sum"].values.astype(float) - tabs[b_]["sum"].values.astype(float)
                dc = kd[idx_c].sum(axis=1) / n_c[idx_c].sum(axis=1)
                de = (flags[a_] - flags[b_])[idx_e].mean(axis=1)
                rows_diff.append(dict(direction=dirn, site=site, target_fpr=int(st[3:]) / 100, a=a_, b=b_,
                                      diff=float((flags[a_] - flags[b_]).mean()),
                                      ci_cluster_lo=np.percentile(dc, 2.5), ci_cluster_hi=np.percentile(dc, 97.5),
                                      ci_event_lo=np.percentile(de, 2.5), ci_event_hi=np.percentile(de, 97.5),
                                      share_cluster_gt0=float((dc > 0).mean())))
pd.DataFrame(rows_ci).to_csv(out / "stats_recall_ci.csv", index=False)
pd.DataFrame(rows_diff).to_csv(out / "stats_paired_diff.csv", index=False)

# realised false-alarm rates at the matched settings (sanity check)
FAg = FA.groupby(["direction", "site", "det", "setting"])[["fp", "neg"]].sum().reset_index()
FAg["fpr"] = FAg.fp / FAg.neg
FAg.to_csv(out / "realised_fpr.csv", index=False)

# latency by event type at default thresholds (forward direction)
L = EV[(EV.direction == "Metompkin->Crisfield") & (EV.setting == "default") & EV.det.isin(["autoenc", "t34_autoenc", "v2_full"])]
Lg = L.groupby(["site", "det", "type"]).agg(events=("detected", "size"), detection_rate=("detected", "mean"),
                                            median_delay_h=("delay_h", "median"),
                                            p25_delay_h=("delay_h", lambda x: x.quantile(0.25)),
                                            p75_delay_h=("delay_h", lambda x: x.quantile(0.75))).reset_index()
Lg.to_csv(out / "latency_by_type.csv", index=False)
print(f"[done] {time.time() - T0:.0f}s -> {out.resolve()}", flush=True)
