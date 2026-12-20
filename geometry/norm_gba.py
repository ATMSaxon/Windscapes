# GlobalBuildingAtlas (Zhu et al., ESSD 2025) LoD1 buildings for one city
# -> <work>/<city>/buildings.parquet (geometry in the city's UTM zone, height_m above
#    ground, var_m2 = GBA height variance, source, source_id)
#    <work>/<city>/gba_summary.json (files, revisions and counts of this extraction)
# GBA ships its polygons in two repositories: GBA.LoD1/Polygon (Google, CLSM and GBA's
# own polygons) and GBA.ODbLPolygon (OpenStreetMap and Microsoft polygons). Heights for
# both are in GBA.LoD1/LoD1/<tile>.json, keyed by source + id + region. Each 5 degree
# tile has one file of each kind in the same continent folder.
# Files are in EPSG:3857 with one feature per line; they are streamed from fixed
# repository revisions, and a feature is kept when its first vertex lies in the city's
# region: the cities.csv square plus a 3 km margin. The margin covers the 1 km tile grid
# overhanging the square by up to 500 m plus the rotated domain's half-diagonal of 1612 m.
import csv, json, os, re, subprocess, sys
import duckdb, numpy as np, pyarrow as pa, pyproj
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
W = os.environ.get("WINDSCAPES_WORK", "work"); RAW = os.environ.get("WINDSCAPES_RAW", "raw") + "/gba"
row = next(r for r in csv.DictReader(open(f"{HERE}/cities.csv")) if r["city"] == city)
lat, lon, half, epsg = float(row["lat"]), float(row["lon"]), float(row["half_km"]) * 1000.0 + 3000.0, int(row["epsg"])
REV = {"GBA.LoD1": "9da24b3a8dce436a7420d5c3589de718d7ba14d6", "GBA.ODbLPolygon": "ddf775455af217f9909593c090a52e67be887e7a"}

# region bounds in EPSG:3857 and lon/lat (the square's edges are sampled because both maps bend it)
cx, cy = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
e = [-half + 2 * half * i / 20 for i in range(21)]
ux = [cx + v for v in e] * 2 + [cx - half] * 21 + [cx + half] * 21
uy = [cy - half] * 21 + [cy + half] * 21 + [cy + v for v in e] * 2
mx, my = pyproj.Transformer.from_crs(epsg, 3857, always_xy=True).transform(ux, uy)
X0, X1, Y0, Y1 = min(mx), max(mx), min(my), max(my)
lo, la = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True).transform(ux, uy)

def tag(v, pos, neg, w): return f"{pos if v >= 0 else neg}{abs(v):0{w}d}"
tiles = set()
for x5 in range(5 * int(min(lo) // 5), 5 * int(max(lo) // 5) + 1, 5):
    for y5 in range(5 * int(min(la) // 5), 5 * int(max(la) // 5) + 1, 5):
        tiles.add(f"{tag(x5, 'e', 'w', 3)}_{tag(y5 + 5, 'n', 's', 2)}_{tag(x5 + 5, 'e', 'w', 3)}_{tag(y5, 'n', 's', 2)}")
# index.txt: repo, path, size from the HF tree API at the revisions above
index = [l.split() for l in open(f"{RAW}/index.txt")]
groups = {}
for repo, path, size in index:
    t = os.path.basename(path).split(".")[0]
    if t not in tiles: continue
    kind = "lod1" if path.startswith("LoD1/") else "poly" if path.startswith("Polygon/") else "odbl"
    folder = path.split("/")[-2]
    groups.setdefault((folder, t), {})[kind] = (repo, path, int(size))
for g, k in groups.items():
    if set(k) != {"poly", "odbl", "lod1"}: sys.exit(f"incomplete GBA tile {g}: {sorted(k)}")
absent = sorted(tiles - {t for _, t in groups})
print(city, "tiles", sorted(tiles), "groups", sorted(groups), "absent", absent, flush=True)

class Stream:
    """One GBA file read through curl without retries, so a broken transfer cannot
    splice repeated bytes into the stream; the byte count is checked against the index."""
    def __init__(self, repo, path, size):
        self.name, self.size, self.n = f"{repo}/{path}", size, 0
        self.p = subprocess.Popen(["curl", "-sfL", f"https://huggingface.co/datasets/zhu-xlab/{repo}/resolve/{REV[repo]}/{path}"],
                                  stdout=subprocess.PIPE, bufsize=1 << 20)
    def lines(self):
        for line in self.p.stdout:
            self.n += len(line); yield line
    def chunks(self):
        while True:
            c = self.p.stdout.read(1 << 24)
            if not c: return
            self.n += len(c); yield c
    def finish(self):
        if self.p.wait() != 0 or self.n != self.size: sys.exit(f"{self.name}: curl rc {self.p.returncode}, {self.n} of {self.size} bytes")

FEATURE = b'{ "type": "Feature"'
FIRST = re.compile(rb'"coordinates": \[[ \[]*(-?[0-9.]+(?:[eE][-+]?[0-9]+)?), (-?[0-9.]+(?:[eE][-+]?[0-9]+)?)')
PROP = re.compile(rb'"properties": \{ "source": "([^"]*)", "id": "?([^",]*)"?, "region": "([^"]*)" \}')
# one complete height entry, closing brace included, so an entry cut by a chunk boundary never matches
NUM = rb'(-?[0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?|null)'
KV = re.compile(rb'"([^"]+)": \{"height": ' + NUM + rb', "var": ' + NUM + rb'\}')

os.makedirs(f"{W}/{city}", exist_ok=True)
tmp = f"{W}/{city}/gba_features.jsonl"
summary = {"revisions": REV, "region_3857": [X0, Y0, X1, Y1], "absent_tiles": absent, "files": {}}
keys = {}                                   # key -> tile group of the kept polygon
dup_same, dup_diff = 0, 0
first_line = {}                             # key -> (line length, first vertex) of the kept polygon
height = {}
with open(tmp, "wb") as out:
    for g in sorted(groups):
        for kind in ("poly", "odbl"):
            s = Stream(*groups[g][kind]); n = kept = bad = 0
            for line in s.lines():
                if not line.startswith(FEATURE): continue
                n += 1
                m = FIRST.search(line); p = PROP.search(line)
                if not (m and p): bad += 1; continue
                if X0 <= float(m.group(1)) <= X1 and Y0 <= float(m.group(2)) <= Y1:
                    k = p.group(1) + p.group(2) + p.group(3); body = line.strip().rstrip(b",")
                    sig = (len(body), m.group(1), m.group(2))
                    if k in keys:
                        if first_line[k] == sig: dup_same += 1
                        else: dup_diff += 1
                        continue
                    keys[k] = g; first_line[k] = sig; kept += 1
                    out.write(body + b"\n")
            s.finish()
            if bad: sys.exit(f"{s.name}: {bad} features not parsed")
            summary["files"][s.name] = {"bytes": s.n, "features": n, "kept": kept}
            print(s.name, n, "features,", kept, "kept", flush=True)
        # heights of this tile group, for the polygons kept from this group
        s = Stream(*groups[g]["lod1"]); tail = b""; entries = 0
        for chunk in s.chunks():
            buf = tail + chunk; end = 0
            for m in KV.finditer(buf):
                entries += 1; end = m.end()
                k = m.group(1)
                if keys.get(k) == g and m.group(2) != b"null" and float(m.group(2)) >= 0:   # -999 marks no estimate
                    height[k.decode()] = (float(m.group(2)), None if m.group(3) == b"null" else float(m.group(3)))
            tail = buf[end:]
            if len(tail) > 4096: sys.exit(f"{s.name}: unparsed text after entry {entries}: {tail[:120]!r}")
        s.finish()
        if tail.strip() != b"}": sys.exit(f"{s.name}: file does not end after the last entry: {tail[-120:]!r}")
        summary["files"][s.name] = {"bytes": s.n, "entries": entries}
        print(s.name, entries, "entries,", len(height), "heights matched so far", flush=True)
first_line.clear()
summary.update(kept=len(keys), duplicate_identical=dup_same, duplicate_different=dup_diff, with_height=len(height))
print("kept", len(keys), "duplicates identical", dup_same, "different", dup_diff, flush=True)
n_kept = len(keys); keys.clear()

# reproject in batches and write; DuckDB only streams the finished batches
import pyarrow.parquet as pq, shapely
to_utm = pyproj.Transformer.from_crs(3857, epsg, always_xy=True)
part = f"{W}/{city}/gba_parts.parquet"
schema = pa.schema([("wkb", pa.binary()), ("height_m", pa.float64()), ("var_m2", pa.float64()),
                    ("source", pa.string()), ("source_id", pa.string())])
writer = pq.ParquetWriter(part, schema)
def flush(rows):
    g = shapely.from_geojson([r[0] for r in rows])
    g = shapely.transform(g, lambda xy: np.column_stack(to_utm.transform(xy[:, 0], xy[:, 1])))
    hv = [height.get(r[2]) for r in rows]
    writer.write_table(pa.table({"wkb": shapely.to_wkb(g), "height_m": [h[0] if h else None for h in hv],
                                 "var_m2": [h[1] if h else None for h in hv], "source": [r[1] for r in rows],
                                 "source_id": [r[2] for r in rows]}, schema=schema))
rows = []
with open(tmp, "rb") as f:
    for line in f:
        d = json.loads(line); p = d["properties"]
        rows.append((json.dumps(d["geometry"]), p["source"], f"{p['source']}{p['id']}{p['region']}"))
        if len(rows) == 50000: flush(rows); rows = []
if rows: flush(rows)
writer.close(); os.remove(tmp)
c = duckdb.connect(); c.sql("LOAD spatial")
c.sql(f"SET memory_limit='500MB'; SET preserve_insertion_order=false; SET temp_directory='{W}/{city}/duckdb_tmp'")
c.sql(f"""COPY (SELECT ST_GeomFromWKB(wkb) AS geom, height_m, var_m2, source, source_id FROM '{part}')
          TO '{W}/{city}/buildings.parquet' (FORMAT parquet)""")
os.remove(part)
rows = c.sql(f"""SELECT source, count(*), count(height_m), round(median(height_m), 1),
                        round(quantile_cont(height_m, 0.99), 1), round(max(height_m), 1)
                 FROM '{W}/{city}/buildings.parquet' GROUP BY 1 ORDER BY 2 DESC""").fetchall()
summary["by_source"] = {r[0]: {"n": r[1], "with_height": r[2], "h_median": r[3], "h_p99": r[4], "h_max": r[5]} for r in rows}
if sum(r[1] for r in rows) != n_kept: sys.exit(f"wrote {sum(r[1] for r in rows)} rows for {n_kept} kept polygons")
json.dump(summary, open(f"{W}/{city}/gba_summary.json", "w"), indent=1)
print(rows, flush=True)
