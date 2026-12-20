# Export one 1 km tile as a LUW profile-mode case.
#   heightmap: building height above ground per dx cell over the whole domain,
#              sampled at cell centres (the solver's voxel centres).
#   STL:       one closed height-field surface (ground slab of base_height plus
#              buildings) in local coordinates with the domain SW corner at 0.
# The outer `clear` metres of the domain stay free of buildings so that the
# buffer nudging zone sees flat ground.
# Wind directions are realised by rotating the city about the tile centre so that
# the wind always blows along +x in the solver (deck angle 270). --angle is the
# meteorological direction the wind comes from (0 = north, 90 = east).
import argparse, json, os, sys, numpy as np, shapely, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hm2stl import write_stl
ap = argparse.ArgumentParser()
ap.add_argument("city"); ap.add_argument("epsg"); ap.add_argument("ix", type=int); ap.add_argument("iy", type=int)
ap.add_argument("--tile", type=float, default=1000.0); ap.add_argument("--buffer", type=float, default=640.0)
ap.add_argument("--clear", type=float, default=160.0); ap.add_argument("--dx", type=float, default=2.0)
ap.add_argument("--base", type=float, default=12.0); ap.add_argument("--min-area", type=float, default=4.0)
ap.add_argument("--angle", type=float, default=270.0)
ap.add_argument("--work", default=os.environ.get("WINDSCAPES_WORK", "work"))
ap.add_argument("--no-stl", action="store_true", help="heightmap and tile.json only; build the STL later with hm2stl.py")
ap.add_argument("--out", required=True)
a = ap.parse_args()
D = a.tile + 2 * a.buffer
cx, cy = (a.ix + 0.5) * a.tile, (a.iy + 0.5) * a.tile           # tile centre in UTM
x0 = cx - D / 2; y0 = cy - D / 2                                # domain SW corner, rotated frame
# Rotation (counter-clockwise, about the tile centre) that maps the wind vector to +x.
phi = np.radians(a.angle); rot = round(-np.degrees(np.arctan2(-np.cos(phi), -np.sin(phi))), 9) + 0.0
n = int(round(D / a.dx))
c = duckdb.connect(); c.sql("LOAD spatial"); c.sql("SET memory_limit='500MB'")
r = D / np.sqrt(2.0) + 1.0                                      # covers the domain at any rotation
t = c.sql(f"""SELECT ST_AsWKB(geom) AS wkb, height_m FROM '{a.work}/{a.city}/buildings.parquet'
              WHERE height_m > 0 AND ST_Area(geom) >= {a.min_area}
                AND ST_Intersects(geom, ST_MakeEnvelope({cx - r},{cy - r},{cx + r},{cy + r}))""").arrow()
if hasattr(t, "read_all"): t = t.read_all()
geoms = shapely.from_wkb(t.column("wkb").to_numpy(zero_copy_only=False)); hs = t.column("height_m").to_numpy()
if rot != 0.0:
    import shapely.affinity
    geoms = np.array([shapely.affinity.rotate(g, rot, origin=(cx, cy)) for g in geoms], dtype=object)
clip = shapely.box(x0 + a.clear, y0 + a.clear, x0 + D - a.clear, y0 + D - a.clear)
geoms = shapely.intersection(geoms, clip); keep = ~shapely.is_empty(geoms)
geoms, hs = geoms[keep], hs[keep]
H = np.zeros((n, n), np.float32)                       # [j (y), i (x)]
xc = x0 + (np.arange(n) + 0.5) * a.dx; yc = y0 + (np.arange(n) + 0.5) * a.dx
for g, h in zip(geoms, hs):
    if g.is_empty: continue
    bx0, by0, bx1, by1 = g.bounds
    i0 = max(0, int(np.floor((bx0 - x0) / a.dx - 0.5))); i1 = min(n, int(np.ceil((bx1 - x0) / a.dx + 0.5)))
    j0 = max(0, int(np.floor((by0 - y0) / a.dx - 0.5))); j1 = min(n, int(np.ceil((by1 - y0) / a.dx + 0.5)))
    if i1 <= i0 or j1 <= j0: continue
    X, Y = np.meshgrid(xc[i0:i1], yc[j0:j1])
    m = shapely.contains_xy(g, X, Y)
    sub = H[j0:j1, i0:i1]; sub[m] = np.maximum(sub[m], h)
H = np.round(H * 10.0) / 10.0
os.makedirs(os.path.join(a.out, "proj_temp"), exist_ok=True)
name = f"{a.city}_{a.ix}_{a.iy}_a{int(round(a.angle)):03d}"
dx = a.dx
ntri = write_stl(H, dx, a.base, os.path.join(a.out, "proj_temp", f"{name}_DEM_PF.stl")) if not a.no_stl else None
np.save(os.path.join(a.out, "heightmap.npy"), H)
fp = H > 0
meta = dict(city=a.city, epsg=int(a.epsg), tile_ix=a.ix, tile_iy=a.iy, name=name, wind_from_deg=a.angle,
            rotation_ccw_deg=float(rot), rotation_origin_utm=[cx, cy],
            frame="solver x = wind direction; world = rotate(solver, -rotation_ccw_deg) about rotation_origin_utm",
            tile_m=a.tile, buffer_m=a.buffer, clear_m=a.clear,
            dx_m=dx, n=n, domain_sw_rotated_frame=[x0, y0], domain_m=D, base_height_m=a.base, min_area_m2=a.min_area,
            tile_box_local_m=[a.buffer, a.buffer + a.tile, a.buffer, a.buffer + a.tile],
            n_buildings=int(len(geoms)), n_triangles=ntri,
            lambda_p_tile=float(fp[int(a.buffer/dx):int((a.buffer+a.tile)/dx), int(a.buffer/dx):int((a.buffer+a.tile)/dx)].mean()),
            h_max_m=float(H.max()), heightmap="heightmap.npy (float32 [y, x], cell centres, m above ground)")
json.dump(meta, open(os.path.join(a.out, "tile.json"), "w"), indent=1)
print(json.dumps(meta))
