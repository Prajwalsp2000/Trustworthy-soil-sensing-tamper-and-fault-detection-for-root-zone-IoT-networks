#!/usr/bin/env python3
"""
Computational-cost benchmark for the headline design (replay check + flat-run check + autoencoder).

Measures, on the machine that runs it, the time per sensor row of: feature construction, autoencoder scoring
(batch and single row), replay check and flat-run check, plus an analytic memory budget per sensor.
No gateway hardware is involved: the numbers describe the computer used, and the chapter discusses how they
scale. Run it on your own computer and report the CPU model that the script prints.

Usage:
  python edge_benchmark.py --met <csv> --cris <csv> --code <folder with soil_trust_v2c.py> --out results_edge
"""
import argparse, json, platform, subprocess, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--met", required=True)
ap.add_argument("--cris", required=True)
ap.add_argument("--code", required=True)
ap.add_argument("--out", default="results_edge")
ap.add_argument("--repeats", type=int, default=5)
a = ap.parse_args()
sys.path.insert(0, a.code)
import soil_anomaly as sa
import soil_trust_v2c as m
import sklearn

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def cpu_name():
    try:
        if platform.system() == "Windows":
            r = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True).stdout.split("\n")
            r = [x.strip() for x in r if x.strip() and x.strip() != "Name"]
            if r:
                return r[0]
        if platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


met = sa.load_site(a.met, ["VFMS-SP-S"])
cris = sa.load_site(a.cris)
# models fitted on the Metompkin training slice only (as in the chapter)
Zt = []
for u, df in met.items():
    p = sa.partner_of(u, met)
    r = sa.UnitRef(df, met[p] if p else None)
    Zt.append(r.z(df, met[p] if p else None).iloc[r.tr])
M = sa.fit_models(pd.concat(Zt), seed=0)

u0 = next(u for u in cris if sa.partner_of(u, cris))
df, pdf = cris[u0], cris[sa.partner_of(u0, cris)]
ctx = m.SiteCtx(cris)
ref = sa.UnitRef(df, pdf)
ur = m.UnitV2(u0, ctx, ref)
n = len(df)


def best(fn):
    ts = []
    for _ in range(a.repeats):
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    return min(ts), res


t_feat, Z = best(lambda: ref.z(df, pdf))
Zv = Z.dropna()
X = Zv.values
t_ae, _ = best(lambda: M["ae"].predict(X))
t_rep, _ = best(lambda: m.dup_flag(df[m.CH]))
t_flat, _ = best(lambda: pd.concat([ur.runs(df[c]) / ur.L[c] for c in m.CH], axis=1).max(axis=1))

# single-row autoencoder forward pass with plain numpy (what a gateway would run per reading)
Ws, bs = M["ae"].coefs_, M["ae"].intercepts_


def forward(x):
    h = x
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W + b
        if i < len(Ws) - 1:
            h = np.tanh(h)
    return float(((h - x) ** 2).mean())


rows = X[:20000]
t0 = time.perf_counter()
for x in rows:
    forward(x)
t_single = (time.perf_counter() - t0) / len(rows)

n_params = int(sum(w.size for w in Ws) + sum(b.size for b in bs))
macs = int(sum(w.size for w in Ws))
res = dict(
    machine=dict(cpu=cpu_name(), platform=platform.platform(), python=platform.python_version(),
                 numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
    rows_processed=n,
    batch_us_per_row=dict(features=t_feat / n * 1e6, autoencoder=t_ae / len(X) * 1e6,
                          replay_check=t_rep / n * 1e6, flat_run_check=t_flat / n * 1e6),
    batch_us_per_row_total=(t_feat / n + t_ae / len(X) + t_rep / n + t_flat / n) * 1e6,
    autoencoder_single_row_numpy_us=t_single * 1e6,
    autoencoder=dict(parameters=n_params, multiply_adds_per_row=macs, features=int(X.shape[1])),
    memory_budget_per_sensor_bytes=dict(
        autoencoder_weights_float32=n_params * 4,
        trailing_median_buffer_7d_float32=7 * 96 * 3 * 4,
        partner_buffer_7d_float32=7 * 96 * 3 * 4,
        replay_hash_history_30_days=30 * 96 * 8,
        replay_hash_history_3_years=3 * 365 * 96 * 8,
        flat_run_counters=3 * 4),
    sampling_interval_s=900,
)
res["memory_budget_per_sensor_bytes"]["total_with_30_day_hash_history"] = sum(
    v for k, v in res["memory_budget_per_sensor_bytes"].items() if k not in ("replay_hash_history_3_years",))
res["memory_budget_per_sensor_bytes"]["total_with_3_year_hash_history"] = sum(
    v for k, v in res["memory_budget_per_sensor_bytes"].items()
    if k not in ("replay_hash_history_30_days", "total_with_30_day_hash_history"))
json.dump(res, open(out / "edge_benchmark.json", "w"), indent=2)
print(json.dumps(res, indent=2))
