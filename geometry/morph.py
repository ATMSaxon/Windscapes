# Per-tile urban morphology on a 1 km grid of the city's UTM projection, inside the
# city's analysis region. Each tile is rasterised at 2 m (cell centres, the tallest
# building wins), the same way export_tile.py builds the solver geometry, so walls
# shared by adjacent buildings do not count as frontal area.
#   lambda_p        built cell fraction
#   lambda_f        frontal area density averaged over the four axis directions
#   h_mean, h_cv    area-weighted building height and its coefficient of variation
#   h_max           tallest cell; hmax_hmean = h_max / h_mean
#   orient_entropy  entropy of footprint edge orientations (18 bins of 5 deg over
#                   0-90 deg, length-weighted, normalised to [0, 1])
#   missing_height  fraction of footprint cells whose building has no height
import csv, os, sys
import numpy as np, shapely, duckdb, pyarrow as pa, pyarrow.parquet as pq, pyproj
from rasterio.features import rasterize
from rasterio.transform import from_origin
city = sys.argv[1]; W = os.environ.get("WINDSCAPES_WORK", "work"); T = 1000.0; DX = 2.0; n = int(T / DX)
row = next(r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cities.csv"))) if r["city"] == city)
epsg, half = int(row["epsg"]), float(row["half_km"]) * 1000.0
cx, cy = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(float(row["lon"]), float(row["lat"]))
ix0, ix1 = int(np.floor((cx - half) / T)), int(np.ceil((cx + half) / T))
iy0, iy1 = int(np.floor((cy - half) / T)), int(np.ceil((cy + half) / T))
c = duckdb.connect(); c.sql("LOAD spatial"); c.sql("SET memory_limit='600MB'")
c.sql(f"""CREATE TABLE b AS SELECT ST_AsWKB(geom) AS wkb, coalesce(height_m, 0) AS h,
          ST_XMin(geom) AS x0, ST_XMax(geom) AS x1, ST_YMin(geom) AS y0, ST_YMax(geom) AS y1
          FROM '{W}/{city}/buildings.parquet'
          WHERE NOT ST_IsEmpty(geom) AND ST_Intersects(geom, ST_MakeEnvelope({ix0 * T},{iy0 * T},{ix1 * T},{iy1 * T}))""")
s2 = np.sqrt(0.5); rows = []
for ix in range(ix0, ix1):
    t = c.sql(f"SELECT wkb, h, y0, y1 FROM b WHERE x1 >= {ix * T} AND x0 <= {(ix + 1) * T}").arrow()
    if hasattr(t, "read_all"): t = t.read_all()
    if t.num_rows == 0: continue
    G = shapely.from_wkb(t.column("wkb").to_numpy(zero_copy_only=False)); Hs = t.column("h").to_numpy()
    bad = ~shapely.is_valid(G); G[bad] = shapely.make_valid(G[bad])
    Y0 = t.column("y0").to_numpy(); Y1 = t.column("y1").to_numpy()
    for iy in range(iy0, iy1):
        k = np.where((Y1 >= iy * T) & (Y0 <= (iy + 1) * T))[0]
        if len(k) == 0: continue
        tr = from_origin(ix * T, (iy + 1) * T, DX, DX)
        o = k[np.argsort(Hs[k])]                                   # ascending, so the tallest is drawn last
        Hm = rasterize(((G[j], float(Hs[j])) for j in o if Hs[j] > 0), out_shape=(n, n), transform=tr, fill=0.0, dtype="float32") if (Hs[o] > 0).any() else np.zeros((n, n), np.float32)
        fp = rasterize(((G[j], 1) for j in o), out_shape=(n, n), transform=tr, fill=0, dtype="uint8")
        built = Hm > 0; nb = int(built.sum())
        if nb == 0: continue
        frontal = (np.abs(np.diff(Hm, axis=0)).sum() + np.abs(np.diff(Hm, axis=1)).sum()) * DX / 4.0
        hw = Hm[built]; hm = hw.mean(); hs = hw.std()
        # orientation entropy from the footprint edges clipped to the tile
        box = shapely.box(ix * T, iy * T, (ix + 1) * T, (iy + 1) * T)
        gi = shapely.intersection(G[k], box); gi = gi[~shapely.is_empty(gi)]
        rings = shapely.get_rings(shapely.get_parts(gi)); xy, ridx = shapely.get_coordinates(rings, return_index=True)
        same = ridx[1:] == ridx[:-1]; e = (xy[1:] - xy[:-1])[same]; L = np.hypot(e[:, 0], e[:, 1])
        ab = np.minimum((np.mod(np.degrees(np.arctan2(e[:, 1], e[:, 0])), 90.0) / 5.0).astype(np.int64), 17)
        hist = np.bincount(ab, L, 18); p = hist / max(hist.sum(), 1e-9); p = p[p > 0]
        nfp = int(fp.sum())
        rows.append((ix, iy, int(len(k)), nb / n ** 2, frontal / T ** 2, float(hm), float(hs / hm), float(hw.max()), float(hw.max() / hm),
                     float(-(p * np.log(p)).sum() / np.log(18)), float((fp.astype(bool) & ~built).sum() / max(nfp, 1))))
cols = ["ix", "iy", "n_bldg", "lambda_p", "lambda_f", "h_mean", "h_cv", "h_max", "hmax_hmean", "orient_entropy", "missing_height"]
out = pa.table({cn: [r[i] for r in rows] for i, cn in enumerate(cols)})
pq.write_table(out, f"{W}/{city}/tiles_1km.parquet")
lp = out.column("lambda_p").to_numpy()
print(city, len(rows), "tiles,", int((lp > 0.1).sum()), "with lambda_p > 0.1")
