#!/bin/bash
# export_geometry.sh <geom dir> [N]: export every tile and wind direction in
# $WINDSCAPES_WORK/manifest.csv as <geom dir>/<city>_<ix>_<iy>_a<angle>/ (heightmap.npy and
# tile.json; worker.sh builds the STL), N exports at a time (default 2). Existing exports are kept.
HERE=$(cd "$(dirname "$0")" && pwd)
export WINDSCAPES_WORK=${WINDSCAPES_WORK:-work}
G=$1; mkdir -p "$G"
python3 - "$HERE/cities.csv" "$WINDSCAPES_WORK/manifest.csv" "$G" <<'PY' |
import sys
import pandas as pd
c = pd.read_csv(sys.argv[1]).set_index("city"); m = pd.read_csv(sys.argv[2])
for r in m[["city", "ix", "iy", "angle"]].drop_duplicates().itertuples():
    print(r.city, c.loc[r.city, "epsg"], r.ix, r.iy, r.angle, f"{sys.argv[3]}/{r.city}_{r.ix}_{r.iy}_a{r.angle:03d}")
PY
xargs -P "${2:-2}" -L 1 bash -c '[ -f "$6/tile.json" ] || python3 "'"$HERE"'/export_tile.py" $1 $2 $3 $4 --angle $5 --no-stl --out $6 > /dev/null || echo "$6 failed"' _
