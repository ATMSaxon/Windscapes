#!/bin/bash
# run_cities.sh [N]: GBA buildings, tile morphology, terrain relief and data coverage for every
# city in cities.csv, N cities at a time (default 2). Output goes to $WINDSCAPES_WORK/<city>/,
# one log per city to $WINDSCAPES_WORK/logs/.
HERE=$(cd "$(dirname "$0")" && pwd)
export WINDSCAPES_WORK=${WINDSCAPES_WORK:-work}
mkdir -p "$WINDSCAPES_WORK/logs"
one() {
  { python3 "$HERE/norm_gba.py" "$1" && python3 "$HERE/morph.py" "$1" &&
    python3 "$HERE/terrain.py" "$1" && python3 "$HERE/coverage.py" "$1"; } > "$WINDSCAPES_WORK/logs/city_$1.log" 2>&1
  echo "$1 rc=$?"
}
export -f one; export HERE
tail -n +2 "$HERE/cities.csv" | cut -d, -f1 | xargs -P "${1:-2}" -I{} bash -c 'one {}'
