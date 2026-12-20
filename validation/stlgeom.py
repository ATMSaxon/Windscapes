"""STL building geometry to a solver heightmap.

read_stl(path) -> (n, 3, 3) float64 triangles (binary or ASCII STL).
heightmap(tris, x0, y0, n, dx) -> (n, n) float32 highest surface at each dx cell centre, the same
rule export_tile.py applies to the production building polygons.
"""
import struct

import numpy as np


def read_stl(path):
    raw = open(path, "rb").read()
    if raw[:5].lower() == b"solid" and b"facet" in raw[:2000]:
        v = [list(map(float, l.split()[1:4])) for l in raw.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
        return np.array(v).reshape(-1, 3, 3)
    n = struct.unpack("<I", raw[80:84])[0]
    rec = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3, 3).astype(np.float64)


def heightmap(tris, x0, y0, n, dx):
    H = np.zeros((n, n), np.float32)
    up = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])[:, 2]
    keep = np.abs(up) > 1e-12  # vertical faces have no area in plan
    off = np.array([[0.5, 0.5]])
    for t in tris[keep]:
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
        i0 = max(int(np.floor((min(ax, bx, cx) - x0) / dx)), 0)
        i1 = min(int(np.floor((max(ax, bx, cx) - x0) / dx)), n - 1)
        j0 = max(int(np.floor((min(ay, by, cy) - y0) / dx)), 0)
        j1 = min(int(np.floor((max(ay, by, cy) - y0) / dx)), n - 1)
        if i1 < i0 or j1 < j0:
            continue
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        for ox, oy in off:
            px, py = x0 + (ii + ox) * dx, y0 + (jj + oy) * dx
            d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d
            l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d
            l3 = 1 - l1 - l2
            inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
            z = l1 * az + l2 * bz + l3 * cz
            np.maximum.at(H, (jj[inside], ii[inside]), z[inside].astype(np.float32))
    return H
