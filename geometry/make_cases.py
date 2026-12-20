# Materialise one folder per manifest row: <cases>/<name>/ with links to the geometry
# (heightmap.npy, tile.json from <geom>/<city>_<ix>_<iy>_a<angle>/) and its own deck.
# Writes <cases>/cases.txt (absolute folder per line, test cases first).
# A case folder that has already been run (done or attempts/) is left untouched and
# reported, so regenerating cases never pairs old results with a new deck or geometry.
# usage: make_cases.py <manifest.csv> <geom dir> <cases dir>
import os, subprocess, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
man, geom, out = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
M = pd.read_csv(man)
os.makedirs(out, exist_ok=True)
missing, kept = [], []
assert M.name.is_unique and M.seed.is_unique
for r in M.itertuples():
    g = f"{geom}/{r.city}_{r.ix}_{r.iy}_a{r.angle:03d}"
    if not os.path.exists(f"{g}/heightmap.npy"): missing.append(g); continue
    d = f"{out}/{r.name}"
    if os.path.exists(f"{d}/done") or os.path.isdir(f"{d}/attempts"): kept.append(d); continue
    os.makedirs(d, exist_ok=True)
    for f in ("heightmap.npy", "tile.json"):
        if os.path.lexists(f"{d}/{f}"): os.remove(f"{d}/{f}")
        os.symlink(f"{g}/{f}", f"{d}/{f}")
    subprocess.run([sys.executable, f"{HERE}/make_deck.py", d, "--seed", str(r.seed), "--inflow", r.inflow], check=True, stdout=subprocess.DEVNULL)
if kept: print(len(kept), "case folders already run, left unchanged, e.g.", kept[:3])
if missing:
    raise SystemExit(f"{len(missing)} geometries missing, e.g. {missing[:3]}")
order = M.assign(o=M.split.map({"test": 0, "val": 1, "train": 2})).sort_values("o", kind="stable")
open(f"{out}/cases.txt", "w").write("".join(f"{out}/{n}\n" for n in order.name))
print(len(M), "cases in", out)
