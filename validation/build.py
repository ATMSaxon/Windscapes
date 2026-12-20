# Build the AIJ wind-tunnel validation cases at full scale on the production grid.
# Usage: build.py <AIJ data root> <output root> <make_deck.py>
# Each case folder holds what the production worker needs (heightmap.npy, tile.json,
# conf.luwpf, case.json) plus inflow.csv (full-scale profile given to the deck) and
# points.csv (measurement points in solver coordinates, z above ground).
# Geometry is rotated so that the wind blows along +x; its origin sits at the domain centre.
# The approach-flow profile keeps its measured shape and is scaled to the production
# speed at 100 m (9.054 m/s); fluctuations use a constant sigma = sqrt(2k/3) averaged over
# the lowest 100 m. One empty-domain run per family records the approach flow that
# reaches the site over the solver's ground.
import json, math, os, subprocess, sys
import numpy as np, pandas as pd
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stlgeom

SRC = OUT = DECK = None
U100 = 0.70 / 0.41 * math.log(201.0)          # production urban inflow at 100 m
CLEAR, PAD = 160.0, 100.0
REC = dict(A="15050148", B="15401456", C="15401792", D="15402669", E="15429018", F="15589622", K="15448051", M="15487858")
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def csv(fam, name):
    df = pd.read_csv(os.path.join(SRC, REC[fam], name), encoding="utf-8-sig")
    df.columns = [c.strip().replace("ｚ", "z") for c in df.columns]
    return df


def approach(fam, scale):
    """Full-scale (z, U) samples and k(z) of the family's approach flow."""
    af = csv(fam, f"AF_case{fam}.csv"); c = list(af.columns)
    zc = [k for k in c if k.lower().startswith("z")][0]; uc = [k for k in c if k.startswith("U")][0]
    z = af[zc].astype(float).values * (1.0 if fam == "E" else scale); U = af[uc].astype(float).values
    if any(k.startswith("k") for k in c): k = af[[k for k in c if k.startswith("k")][0]].astype(float).values
    elif any("<u'2>" in k for k in c): k = 0.5 * af[[x for x in c if x.startswith("<")]].astype(float).values.sum(1)
    else: k = 0.906 * af[[x for x in c if x.startswith("u_rms")][0]].astype(float).values ** 2
    o = np.argsort(z); return z[o], U[o], k[o]


def inflow_profile(z, U, k):
    """Full-scale profile on 0..1200 m, scaled to U100 at 100 m, and the VK sigma (m/s)."""
    lo = slice(0, 3)
    a_lo = np.polyfit(np.log(z[lo]), np.log(U[lo]), 1)            # power law below the first point
    fit = z <= max(150.0, z[min(3, len(z) - 1)])
    a_hi = np.polyfit(np.log(z[fit]), np.log(U[fit]), 1)          # power law to reach 100 m if needed
    zz = np.arange(0.0, 1201.0, 1.0)
    uu = np.interp(zz, z, U)
    below = zz < z[0]; uu[below] = np.exp(np.polyval(a_lo, np.log(np.maximum(zz[below], 0.25))))
    if z[-1] < 100.0:                                               # extend to 1.5 x 100 m, then constant
        top = min(150.0, 1200.0); ext = (zz > z[-1]) & (zz <= top)
        uu[ext] = np.exp(np.polyval(a_hi, np.log(zz[ext]))); uu[zz > top] = uu[zz <= top][-1]
    s = U100 / np.interp(100.0, zz, uu)
    km = np.mean(np.interp(np.arange(2.0, 101.0, 2.0), z, k))
    return zz, uu * s, math.sqrt(2.0 * km / 3.0) * s, s


def rot(x, y, phi):
    c, s = math.cos(phi), math.sin(phi); return x * c - y * s, x * s + y * c


def boxes(n, dx, tops):
    H = np.zeros((n, n), np.float32)
    for x0, x1, y0, y1, h in tops:
        H[int(round(y0 / dx)):int(round(y1 / dx)), int(round(x0 / dx)):int(round(x1 / dx))] = np.maximum(
            H[int(round(y0 / dx)):int(round(y1 / dx)), int(round(x0 / dx)):int(round(x1 / dx))], h)
    return H


def rect_tris(rects):
    """Axis-aligned blocks (x0, x1, y0, y1, h) in the geometry frame as roof triangles."""
    t = []
    for x0, x1, y0, y1, h in rects:
        t += [[(x0, y0, h), (x1, y0, h), (x1, y1, h)], [(x0, y0, h), (x1, y1, h), (x0, y1, h)]]
    return np.array(t, float)


def geometry(fam, scale, cfg):
    """Full-scale roof/terrain triangles in the experiment frame (origin at the data origin)."""
    if fam == "A": r = [(-0.04, 0.04, -0.04, 0.04, 0.16)]
    elif fam == "B": r = [(-0.025, 0.025, -0.10, 0.10, 0.20)]
    elif fam == "C":
        r = [(i * 0.4 - 0.1, i * 0.4 + 0.1, j * 0.4 - 0.1, j * 0.4 + 0.1, 0.2) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        if cfg != "0D": r.append((-0.1, 0.1, -0.1, 0.1, 0.2 * int(cfg[0])))
    elif fam == "K":   # 9 x 9 aligned cubes of side H = 0.06 at pitch 2H; origin at the windward face of row 4
        r = [(-0.36 + 0.12 * i, -0.30 + 0.12 * i, 0.12 * j - 0.03, 0.12 * j + 0.03, 0.06) for i in range(9) for j in range(-4, 5)]
    else:
        t = stlgeom.read_stl(os.path.join(SRC, REC[fam], f"BD_case{fam}.stl")) * scale
        if fam == "F": t[..., 2] = np.maximum(t[..., 2] - 10.0, 0.0)   # model base raised by 10 m
        return t
    return rect_tris(r) * scale


def flow_dir(fam, wd):
    """Unit flow vector (towards which the wind blows) in the experiment frame."""
    if fam in "ABK": return 1.0, 0.0
    if fam == "C": t = math.radians(wd); return math.cos(t), -math.sin(t)
    if fam == "D": t = math.radians(wd); return math.cos(t), math.sin(t)   # mirror convention checked in extract
    b = math.radians((COMPASS.index(wd) * 22.5 if isinstance(wd, str) else wd) + 180.0)
    if fam in "EF": return math.sin(b), math.cos(b)                       # x east, y north
    return math.cos(b), -math.sin(b)                                      # M: x north, y west


def points(fam, wd, cfg, scale):
    """Measurement points (No., x, y, z) full scale in the experiment frame, z above the model floor
    (the solver ground; terrain in F and M is part of the heightmap)."""
    if fam == "A": d = csv(fam, "RS-caseA.csv"); s = scale
    elif fam == "B": d = csv(fam, "RS_caseB.csv"); s = scale * 1e-3
    elif fam == "C": d = csv(fam, "RS_caseC.csv"); d = d[(d["WD (deg.)"] == wd) & (d["CB"] == cfg)]; s = scale
    elif fam == "D":
        d = pd.concat([csv(fam, "RS-T_caseD.csv").assign(src="T"), csv(fam, "RS-S_caseD.csv").assign(src="S", **{"WD (deg)": 0})])
        d = d[d["WD (deg)"] == wd]; s = scale
    elif fam == "E": d = csv(fam, "RS_caseE.csv"); d = d[d["Wind_direction"] == wd]; d = d[d["case"] == cfg]; s = 1.0
    elif fam == "F":
        wt = csv(fam, "RS-WT_caseF.csv").assign(src="WT"); wt[["x", "y", "z"]] *= scale; wt["z"] -= 10.0
        fo = csv(fam, "RS-FO_caseF.csv").assign(src="FO")
        d = pd.concat([wt, fo]); d = d[d["WD"] == wd]; s = 1.0
    elif fam == "K": d = csv(fam, "RS_caseK.csv"); d.insert(0, "No.", np.arange(1, len(d) + 1)); s = scale
    elif fam == "M":
        d = csv(fam, "RS-WT_caseM.csv"); d = d[d["WD (deg)"] == wd].copy()
        s = scale
    xc = [c for c in d.columns if c.split("(")[0].split("[")[0].strip() == "x"][0]
    yc = [c for c in d.columns if c.split("(")[0].split("[")[0].strip() == "y"][0]
    zc = [c for c in d.columns if c.split("(")[0].split("[")[0].strip() == "z"][0]
    out = pd.DataFrame(dict(no=d["No."].values, x=d[xc].astype(float) * s, y=d[yc].astype(float) * s, z=d[zc].astype(float) * s))
    if "src" in d: out["src"] = d["src"].values
    return out.reset_index(drop=True)


def remove_new_buildings(H, dx, D):
    """Case E before construction: drop buildings A (60 m) and B, C (18 m) near the origin."""
    lab, n = ndimage.label(H > 12.0)
    c = D / 2.0; jj, ii = np.indices(H.shape); r = np.hypot((ii + 0.5) * dx - c, (jj + 0.5) * dx - c)
    gone = []
    for k in range(1, n + 1):
        m = lab == k; hm = float(H[m].max())
        if r[m].min() < 120.0 and (abs(hm - 60.0) < 2.0 or abs(hm - 18.0) < 1.5):
            gone.append((round(hm, 1), int(m.sum()), round(float(r[m].min()), 1))); H[m] = 0.0
    return H, gone


def write_case(name, H, D, dx, nest, height, pts, box, inflow, sigma, meta):
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "heightmap.npy"), H.astype(np.float32))
    json.dump(dict(name=name, dx_m=dx, n=H.shape[0], domain_m=D, base_height_m=12.0, clear_m=CLEAR,
                   h_max_m=float(H.max()), tile_box_local_m=box[:4], **meta), open(os.path.join(d, "tile.json"), "w"), indent=1)
    np.savetxt(os.path.join(d, "inflow.csv"), np.c_[inflow[0], inflow[1]], delimiter=",", header="z,U", comments="", fmt="%.3f")
    if pts is not None: pts.to_csv(os.path.join(d, "points.csv"), index=False)
    cmd = [sys.executable, DECK, d, "--seed", "1", "--profile", os.path.join(d, "inflow.csv"), "--vk-sigma", "%.4f" % sigma,
           "--box", ",".join("%g" % v for v in box), "--levels", "1", "--interval", "1", "--sample", "1200",
           "--nest", ",".join("%g" % h for h in nest), "--height", "%g" % height]
    print(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip())
    return d


SCALE = dict(A=250, B=250, C=100, D=400, E=250, F=800, K=1000 / 3, M=600)
RUNS = ([("A", None, None), ("B", None, None), ("K", None, None)]
        + [("C", wd, cb) for cb in ("0D", "1D", "2D") for wd in (0, 22.5, 45)]
        + [("D", wd, None) for wd in (0, 22.5, 45)]
        + [("E", wd, cfg) for cfg in ("bc", "ac") for wd in COMPASS]
        + [("F", wd, None) for wd in COMPASS]
        + [("M", wd, None) for wd in (175, 180, 185)])
FINE = {("A", None, None), ("K", None, None), ("D", 0, None), ("E", "N", "ac"), ("E", "E", "bc"), ("E", "S", "ac"), ("E", "W", "bc")}


def build(fam, wd, cfg, dx, tag):
    sc = SCALE[fam]
    z, U, k = approach(fam, sc); zz, uu, sigma, s = inflow_profile(z, U, k)
    tris = geometry(fam, sc, cfg)
    pts = points(fam, wd, cfg, sc)
    R = max(float(np.hypot(tris[..., 0], tris[..., 1]).max()), float(np.hypot(pts.x, pts.y).max()) + 40.0)
    D = 32.0 * math.ceil(2.0 * (R + CLEAR + PAD) / 32.0); n = int(round(D / dx))
    fx, fy = flow_dir(fam, wd); phi = -math.atan2(fy, fx)
    t = tris.copy(); t[..., 0], t[..., 1] = rot(tris[..., 0], tris[..., 1], phi); t[..., :2] += D / 2.0
    H = stlgeom.heightmap(t, 0.0, 0.0, n, dx); H[H < 0.5] = 0.0
    meta = dict(family=fam, wd=wd, config=cfg, scale=sc, rotation_rad=phi, velocity_scale=s, vk_sigma_ms=sigma)
    if fam == "E" and cfg == "bc": H, meta["removed"] = remove_new_buildings(H, dx, D)
    xs, ys = rot(pts.x.values, pts.y.values, phi); pts["xs"] = xs + D / 2.0; pts["ys"] = ys + D / 2.0
    pts["zg"] = H[np.clip((pts["ys"] / dx).astype(int), 0, n - 1), np.clip((pts["xs"] / dx).astype(int), 0, n - 1)]
    m = 12.0
    box = [dx * math.floor((pts["xs"].min() - m) / dx), dx * math.ceil((pts["xs"].max() + m) / dx),
           dx * math.floor((pts["ys"].min() - m) / dx), dx * math.ceil((pts["ys"].max() + m) / dx),
           dx * math.ceil((pts.z.max() + 8.0) / dx)]
    hmax = float(H.max()); nest = [max(100.0, 8.0 * math.ceil(1.25 * hmax / 8.0))]
    height = min(640.0, 8.0 * math.ceil(max(400.0, 3.0 * hmax) / 8.0))
    name = f"{fam}" + (f"_{cfg}" if cfg else "") + (f"_{str(wd).replace('.', 'p')}" if wd is not None else "") + tag
    write_case(name, H, D, dx, nest, height, pts, box, (zz, uu), sigma, meta)
    return name, D, nest, height, (zz, uu), sigma, meta


if __name__ == "__main__":
    SRC, OUT, DECK = sys.argv[1:4]
    os.makedirs(OUT, exist_ok=True)
    names, fam_done = [], {}
    only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
    for fam, wd, cfg in RUNS:
        if only and fam not in only: continue
        for dx, tag in [(2.0, "")] + ([(1.0, "_dx1")] if (fam, wd, cfg) in FINE else []):
            name, D, nest, height, inflow, sigma, meta = build(fam, wd, cfg, dx, tag); names.append(name)
            if tag == "" and fam not in fam_done:     # empty-domain approach flow for this family
                fam_done[fam] = 1; c = D / 2.0
                box = [c - 16.0, c + 16.0, c - 16.0, c + 16.0, height - 200.0]
                ename = f"{fam}_empty"
                write_case(ename, np.zeros((int(round(D / dx)),) * 2, np.float32), D, dx, nest, height, None, box,
                           inflow, sigma, dict(meta, config="empty", removed=None)); names.append(ename)
    open(os.path.join(OUT, "cases.txt" if not only else f"cases_{'_'.join(sorted(only))}.txt"), "w").write("\n".join(names) + "\n")
