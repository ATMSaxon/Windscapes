# Closed height-field STL from a heightmap (building height above ground per dx cell):
# a ground slab of thickness `base` plus the buildings, one surface, domain SW corner at 0.
import struct, numpy as np

def write_stl(H, dx, base, path):
    H = np.round(H * 10.0) / 10.0                      # equal roofs merge into long runs
    Z = H + base; n = Z.shape[0]; D = n * dx
    tris = []
    def quad(p0, p1, p2, p3):  # counter-clockwise seen from outside
        tris.append((p0, p1, p2)); tris.append((p0, p2, p3))
    for j in range(n):                                 # top faces, runs of equal height along x
        row = Z[j]; i = 0
        while i < n:
            k = i
            while k + 1 < n and row[k + 1] == row[i]: k += 1
            z = float(row[i]); xa, xb, ya, yb = i * dx, (k + 1) * dx, j * dx, (j + 1) * dx
            quad((xa, ya, z), (xb, ya, z), (xb, yb, z), (xa, yb, z)); i = k + 1
    Zp = np.pad(Z, 1, constant_values=0.0)             # outside the domain the "height" is 0
    for j in range(n):                                 # walls normal to x
        for i in range(n + 1):
            zl, zr = float(Zp[j + 1, i]), float(Zp[j + 1, i + 1])
            if zl == zr: continue
            x = i * dx; ya, yb = j * dx, (j + 1) * dx; zlo, zhi = min(zl, zr), max(zl, zr)
            if zl > zr: quad((x, ya, zlo), (x, yb, zlo), (x, yb, zhi), (x, ya, zhi))   # faces +x
            else:       quad((x, yb, zlo), (x, ya, zlo), (x, ya, zhi), (x, yb, zhi))   # faces -x
    for i in range(n):                                 # walls normal to y
        for j in range(n + 1):
            zb, zt = float(Zp[j, i + 1]), float(Zp[j + 1, i + 1])
            if zb == zt: continue
            y = j * dx; xa, xb = i * dx, (i + 1) * dx; zlo, zhi = min(zb, zt), max(zb, zt)
            if zb > zt: quad((xb, y, zlo), (xa, y, zlo), (xa, y, zhi), (xb, y, zhi))   # faces +y
            else:       quad((xa, y, zlo), (xb, y, zlo), (xb, y, zhi), (xa, y, zhi))   # faces -y
    quad((0, 0, 0), (0, D, 0), (D, D, 0), (D, 0, 0))   # bottom, faces -z
    with open(path, "wb") as f:
        f.write(b"\0" * 80); f.write(struct.pack("<I", len(tris)))
        for p0, p1, p2 in tris:
            nrm = np.cross(np.subtract(p1, p0), np.subtract(p2, p0)); nrm = nrm / (np.linalg.norm(nrm) or 1.0)
            f.write(struct.pack("<12fH", *nrm, *p0, *p1, *p2, 0))
    return len(tris)

if __name__ == "__main__":
    # hm2stl.py <case dir>: rebuild proj_temp/<name>_DEM_PF.stl from heightmap.npy and tile.json
    import json, os, sys
    d = sys.argv[1]; m = json.load(open(os.path.join(d, "tile.json")))
    os.makedirs(os.path.join(d, "proj_temp"), exist_ok=True)
    nt = write_stl(np.load(os.path.join(d, "heightmap.npy")), m["dx_m"], m["base_height_m"],
                   os.path.join(d, "proj_temp", m["name"] + "_DEM_PF.stl"))
    if m.get("n_triangles") is not None: assert nt == m["n_triangles"], (nt, m["n_triangles"])
