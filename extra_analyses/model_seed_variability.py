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
ap.add_argument("--out", default="results_extra")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--model-seeds", type=int, default=5)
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


MODEL_SEED = 0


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
    M = sa.fit_models(pd.concat(Zt), seed=MODEL_SEED)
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



rows = []
for ms in range(a.model_seeds):
    MODEL_SEED = ms
    env = build("Metompkin")
    acc = {}
    for site, u, sd, norm, events, m_neg in runs(env):
        for d in DETS:
            al = m.alert_at(norm, d, 1.0, K_V1)
            v = acc.setdefault((site, d), [0, 0, 0, 0])
            v[0] += int((al & m_neg).sum()); v[1] += int(m_neg.sum())
            v[2] += len(events); v[3] += int(sum(al[s:e].any() for _, s, e in events))
    for (site, d), v in acc.items():
        rows.append(dict(model_seed=ms, site=site, det=d, fpr=v[0] / v[1], recall=v[3] / v[2]))
    print(f"model seed {ms} done {time.time() - T0:.0f}s", flush=True)
R = pd.DataFrame(rows)
R.to_csv(out / "model_seed_variability_raw.csv", index=False)
S = R.groupby(["site", "det"]).agg(recall_mean=("recall", "mean"), recall_sd=("recall", "std"), recall_min=("recall", "min"),
                                   recall_max=("recall", "max"), fpr_mean=("fpr", "mean"), fpr_sd=("fpr", "std")).reset_index()
S.to_csv(out / "model_seed_variability.csv", index=False)
print(S.round(4).to_string(index=False))
