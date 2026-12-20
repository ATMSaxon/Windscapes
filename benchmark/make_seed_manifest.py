"""Manifest of repeated-seed cases: for each test city, the first tile at 0 deg with urban
inflow, run again with three new synthetic-turbulence seeds (9000 onwards)."""
import sys
import pandas as pd
M = pd.read_csv(sys.argv[1])
base = M[(M.split == "test") & (M.angle == 0) & (M.inflow == "urban")].groupby("city").head(1)
rows, seed = [], 9000
for r in base.itertuples():
    for k in range(3):
        d = r._asdict(); d.pop("Index")
        d.update(seed=seed, part="seed", name=f"{r.city}_{r.ix}_{r.iy}_a{r.angle:03d}_urb_s{seed}")
        rows.append(d); seed += 1
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
print(len(rows), "cases from", list(base.name))
