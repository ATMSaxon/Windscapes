# Data coverage per candidate tile. Many sources stop at a city or district boundary,
# so an area without buildings can mean "no data" rather than open ground. The
# coverage mask is the 50 m grid of cells holding a footprint, closed with a 300 m
# disk and with enclosed gaps filled (parks, lakes and rail yards inside the city stay
# covered; land beyond the last building at the data boundary does not).
# Adds to <city>/tiles_1km.parquet:
#   uncovered_frac  share of the 3224 m square around the tile centre (the area any
#                   rotation of the 2280 m domain can reach) outside the mask
#   hmax_reach_m    tallest footprint height within the same square
import csv, os, sys
import duckdb, numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyproj
from scipy.ndimage import binary_closing, binary_fill_holes
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
W = os.environ.get("WINDSCAPES_WORK", "work")
row = next(r for r in csv.DictReader(open(f"{HERE}/cities.csv")) if r["city"] == city)
epsg, half = int(row["epsg"]), float(row["half_km"]) * 1000.0
cx, cy = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(float(row["lon"]), float(row["lat"]))
G, REACH = 50.0, 1612.2
x0, y0 = cx - half - 2000.0, cy - half - 2000.0; n = int(np.ceil((2 * half + 4000.0) / G))
c = duckdb.connect(); c.sql("LOAD spatial")
b = c.sql(f"""SELECT ST_X(ST_Centroid(geom)) AS x, ST_Y(ST_Centroid(geom)) AS y, coalesce(height_m, 0) AS h
              FROM '{W}/{city}/buildings.parquet'""").fetchnumpy()
i = np.floor((b["x"] - x0) / G).astype(int); j = np.floor((b["y"] - y0) / G).astype(int)
ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
occ = np.zeros((n, n), bool); occ[j[ok], i[ok]] = True
hmax = np.zeros((n, n), np.float32); np.maximum.at(hmax, (j[ok], i[ok]), b["h"][ok].astype(np.float32))
r = int(round(300.0 / G)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disk = xx ** 2 + yy ** 2 <= r ** 2
mask = binary_fill_holes(binary_closing(np.pad(occ, r), structure=disk))[r:-r, r:-r]
t = pq.read_table(f"{W}/{city}/tiles_1km.parquet").to_pandas()
unc, hr = [], []
k = int(round(REACH / G))
for ix, iy in zip(t["ix"], t["iy"]):
    ci = int(round(((ix + 0.5) * 1000.0 - x0) / G)); cj = int(round(((iy + 0.5) * 1000.0 - y0) / G))
    sl = (slice(max(cj - k, 0), cj + k), slice(max(ci - k, 0), ci + k))
    unc.append(float(1.0 - mask[sl].mean()) if mask[sl].size else 1.0); hr.append(float(hmax[sl].max()) if hmax[sl].size else 0.0)
t["uncovered_frac"] = unc; t["hmax_reach_m"] = hr
pq.write_table(pa.Table.from_pandas(t, preserve_index=False), f"{W}/{city}/tiles_1km.parquet")
print(city, "tiles with uncovered_frac < 0.05: %d of %d; covered share of region %.2f" % (int((np.array(unc) < 0.05).sum()), len(unc), mask.mean()))
