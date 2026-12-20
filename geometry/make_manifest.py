# Build the production case list from selected_tiles.csv and the city split.
# Split: Tokyo, New York, Amsterdam and Accra set the solver configuration (validation runs),
# so they are always training cities. The split is drawn over all cities in
# cities.csv, so it does not change when a city ends up with fewer tiles.
# Per region, the other cities are shuffled with a fixed seed; the first goes to test
# (and a second in the largest regions until 12 test cities), then validation
# until 5, the rest train.
# Cases per tile, one simulation each:
#   train / val   wind from 0, 90, 180, 270 deg, urban inflow
#   test          0, 90, 180, 270 urban inflow; 45, 135, 225, 315 urban inflow;
#                 0, 90, 180, 270 suburban inflow
# Every case gets its own synthetic-turbulence seed (running index from 1000).
import csv, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
W = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("WINDSCAPES_WORK", "work")
cities = pd.read_csv(f"{HERE}/cities.csv")
sel = pd.read_csv(f"{W}/selected_tiles.csv")
DEV = {"tokyo", "nyc", "amsterdam", "accra"}
rng = np.random.default_rng(20261213)
order = {r: list(rng.permutation(sorted(set(g.city) - DEV))) for r, g in cities.groupby("region")}
split = {c: "train" for c in DEV}
for r, cs in order.items():                                          # one test city per region
    if cs: split[cs[0]] = "test"
big = sorted(order, key=lambda r: -len(order[r]))
k = 0
while sum(v == "test" for v in split.values()) < 12 and k < len(big):
    cs = order[big[k]]
    if len(cs) > 3 and cs[1] not in split: split[cs[1]] = "test"
    k += 1
for r in big:                                                        # validation: next city in the largest regions
    if sum(v == "val" for v in split.values()) >= 5: break
    cs = [c for c in order[r] if c not in split]
    if len(cs) > 2: split[cs[0]] = "val"
for c in cities.city: split.setdefault(c, "train")
cases = []; seed = 1000
def add(row, angle, inflow, n, part):
    global seed
    for _ in range(n):
        cases.append(dict(city=row.city, ix=int(row.ix), iy=int(row.iy), angle=angle, inflow=inflow, seed=seed,
                          split=split[row.city], part=part)); seed += 1
for row in sel.itertuples():
    s = split[row.city]
    for a in (0, 90, 180, 270): add(row, a, "urban", 1, "main")
    if s == "test":
        for a in (45, 135, 225, 315): add(row, a, "urban", 1, "oblique")
        for a in (0, 90, 180, 270): add(row, a, "suburban", 1, "suburban")
M = pd.DataFrame(cases)
M["name"] = [f"{r.city}_{r.ix}_{r.iy}_a{r.angle:03d}_{r.inflow[:3]}_s{r.seed}" for r in M.itertuples()]
n_tiles = sel[["city", "ix", "iy"]].drop_duplicates().shape[0]
if not (sel.city.nunique() == len(cities) == 60 and n_tiles == len(sel) == 240 and len(M) == 1344 and M.name.is_unique):
    raise SystemExit(f"{sel.city.nunique()} cities, {n_tiles} tiles, {len(M)} cases; expected 60, 240, 1344")
M.to_csv(f"{W}/manifest.csv", index=False)
json.dump(split, open(f"{W}/city_split.json", "w"), indent=1)
print(M.groupby(["split", "part"]).size().to_string())
print("total", len(M), "cases;", M[["city", "ix", "iy", "angle"]].drop_duplicates().shape[0], "geometries")
print({s: sorted(c for c, v in split.items() if v == s) for s in ("test", "val")})
