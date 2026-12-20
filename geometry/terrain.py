# Terrain relief per candidate tile from Copernicus GLO-30 (a surface model, so
# buildings are removed with a 150 m minimum filter before taking statistics).
# Adds relief_m (p95 - p5 of the filtered ground over the 1140 m radius disk around the tile
# centre, which the 2280 m domain covers at every wind direction)
# to $WINDSCAPES_WORK/<city>/tiles_1km.parquet.
import csv, math, os, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyproj, rasterio
from rasterio.merge import merge
from scipy.ndimage import minimum_filter
city = sys.argv[1]
row = next(r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cities.csv"))) if r["city"] == city)
lat, lon, half, epsg = float(row["lat"]), float(row["lon"]), float(row["half_km"]) * 1000.0, int(row["epsg"])
P = os.environ.get("WINDSCAPES_WORK", "work") + f"/{city}/tiles_1km.parquet"
t = pq.read_table(P).to_pandas()
to_ll = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
D = 2280.0
cx = (t["ix"].to_numpy() + 0.5) * 1000.0; cy = (t["iy"].to_numpy() + 0.5) * 1000.0
lo, la = to_ll.transform(np.r_[cx - D, cx + D], np.r_[cy - D, cy + D])
srcs = []
for la_i in range(math.floor(min(la)), math.floor(max(la)) + 1):
    for lo_i in range(math.floor(min(lo)), math.floor(max(lo)) + 1):
        ns = f"{'N' if la_i >= 0 else 'S'}{abs(la_i):02d}_00"; ew = f"{'E' if lo_i >= 0 else 'W'}{abs(lo_i):03d}_00"
        n = f"Copernicus_DSM_COG_10_{ns}_{ew}_DEM"
        srcs.append(rasterio.open(f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"))
dem, tr = merge(srcs, bounds=(min(lo) - 0.01, min(la) - 0.01, max(lo) + 0.01, max(la) + 0.01))
dem = dem[0].astype(np.float32)
ground = minimum_filter(dem, size=5)                              # 5 px of ~30 m
inv = ~tr
rel = []
for x, y in zip(cx, cy):
    xs, ys = np.meshgrid(np.linspace(x - D / 2, x + D / 2, 39), np.linspace(y - D / 2, y + D / 2, 39))
    inside = (xs - x) ** 2 + (ys - y) ** 2 <= (D / 2) ** 2
    xs, ys = xs[inside], ys[inside]
    lo_s, la_s = to_ll.transform(xs.ravel(), ys.ravel())
    c, r = inv * (np.asarray(lo_s), np.asarray(la_s))
    v = ground[np.clip(np.asarray(r).astype(int), 0, ground.shape[0] - 1), np.clip(np.asarray(c).astype(int), 0, ground.shape[1] - 1)]
    rel.append(float(np.percentile(v, 95) - np.percentile(v, 5)))
t["relief_m"] = rel
pq.write_table(pa.Table.from_pandas(t, preserve_index=False), P)
print(city, "relief p50 %.1f m, tiles under 25 m: %d of %d" % (np.median(rel), int((np.array(rel) < 25).sum()), len(rel)))
