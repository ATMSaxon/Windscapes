# Choose 4 tiles per city by farthest-point sampling in a morphology space pooled
# over all cities.
# Candidates: lambda_p >= 0.1, at least 50 buildings, terrain relief under 25 m,
# fewer than 10 % of footprint cells without a height, and the tallest building the
# rotated 2280 m domain can reach at most 450 m (the domain height is capped at 640 m).
# Building data extend 2 km beyond the analysis region, so every tile's domain is
# covered at every wind direction. Chosen tiles of one city keep their domains apart
# (tile indices differ by at least 2 in x or y).
# Features (z-scored over the pooled candidates): lambda_p, lambda_f, log h_mean,
# h_cv, log(h_max / h_mean), street-orientation entropy.
import csv, json, os, sys
import numpy as np, pandas as pd
W = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("WINDSCAPES_WORK", "work")
N_PER_CITY = 4
cities = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cities.csv"))))
frames = []
for r in cities:
    p = f"{W}/{r['city']}/tiles_1km.parquet"
    if not os.path.exists(p): raise SystemExit(f"{r['city']}: no tiles_1km.parquet")
    t = pd.read_parquet(p); t["city"] = r["city"]
    need = ["lambda_p", "n_bldg", "relief_m", "missing_height", "hmax_reach_m"]
    miss = [k for k in need if k not in t.columns]
    if miss: raise SystemExit(f"{r['city']}: tiles_1km.parquet lacks {miss}")
    hcap = 450.0
    t["candidate"] = ((t["lambda_p"] >= 0.1) & (t["n_bldg"] >= 50) & (t["relief_m"] < 25.0) & (t["missing_height"] < 0.1)
                      & (t["hmax_reach_m"] <= hcap))
    frames.append(t)
T = pd.concat(frames, ignore_index=True)
C = T[T["candidate"]].copy()
F = np.c_[C["lambda_p"], C["lambda_f"], np.log(C["h_mean"]), C["h_cv"], np.log(C["hmax_hmean"]), C["orient_entropy"]]
F = (F - F.mean(0)) / F.std(0)
C["f"] = list(F)
picked = []
for city, g in C.groupby("city", sort=False):
    X = np.stack(g["f"].to_numpy()); ij = g[["ix", "iy"]].to_numpy()
    chosen = [int(np.argmax(np.linalg.norm(X, axis=1)))]           # start from the most extreme tile
    while len(chosen) < N_PER_CITY:
        d = np.min(np.linalg.norm(X[:, None, :] - X[None, chosen, :], axis=2), axis=1)
        far = np.max(np.abs(ij[:, None, :] - ij[None, chosen, :]), axis=2).min(axis=1) >= 2
        d[~far] = -1.0; d[chosen] = -1.0
        if d.max() < 0: break
        chosen.append(int(np.argmax(d)))
    for rank, k in enumerate(chosen):
        r = g.iloc[k]
        picked.append(dict(city=city, ix=int(r["ix"]), iy=int(r["iy"]), rank=rank, n_candidates=len(g),
                           **{c: float(r[c]) for c in ["lambda_p", "lambda_f", "h_mean", "h_cv", "h_max", "hmax_hmean", "orient_entropy"]},
                           relief_m=float(r.get("relief_m", np.nan))))
P = pd.DataFrame(picked)
P.to_csv(f"{W}/selected_tiles.csv", index=False)
cnt = P.groupby("city").size()
print(cnt.to_string())
short = {r["city"]: int(cnt.get(r["city"], 0)) for r in cities if cnt.get(r["city"], 0) < N_PER_CITY}
print("cities with fewer than", N_PER_CITY, "tiles:", short)
print("pooled candidate quantiles (10/50/90) vs chosen:")
for c in ["lambda_p", "lambda_f", "h_mean", "h_max", "orient_entropy"]:
    print(f"  {c:15s} candidates {np.round(np.quantile(C[c], [0.1, 0.5, 0.9]), 2)}  chosen {np.round(np.quantile(P[c], [0.1, 0.5, 0.9]), 2)}")
