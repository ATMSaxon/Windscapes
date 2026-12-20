# Compare the validation runs with the AIJ measurements.
# Usage: extract.py <AIJ data root> <validation root>   (writes <root>/compare/*.csv and metrics.csv)
# Simulated values are taken at each measurement point by trilinear interpolation over fluid
# cells of the time statistics (mean, stress) and of the time mean of the 3-D speed from the
# frames; a point that falls in a solid cell takes the nearest fluid cell of its layer.
# Velocities are rotated back to the experiment frame. Both sides are normalised by their own
# approach flow at the family's reference height: the measured approach-flow profile for the
# experiment and the empty-domain run at the site for the simulation.
import glob, json, math, os, sys
import h5py, numpy as np, pandas as pd

SRC, ROOT = sys.argv[1:3]
OUT = os.path.join(ROOT, "compare"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build as B   # noqa: E402  (data readers and constants)
B.SRC = SRC

# reference height (full scale, m) and how the measured values are normalised
ZREF = dict(A=40.0, B=50.0, C=2.0, D=100.0, E=15.9, F=500.0, K=20.0, M=41.0)
W_HIT, D_HIT = 0.25, 0.05


def load(case):
    d = os.path.join(ROOT, case)
    if not os.path.exists(os.path.join(d, "done")): return None
    t = json.load(open(os.path.join(d, "tile.json"))); deck = open(os.path.join(d, "conf.luwpf")).read()
    box = [float(v) for v in deck.split("dataset_output_box_m = [")[1].split("]")[0].split(",")]
    with h5py.File(glob.glob(os.path.join(d, "RESULTS/dataset/*_stats.h5"))[0], "r") as h:
        m = h["mean"][:].astype(np.float64); s = h["stress"][:].astype(np.float64); fl = h["fluid"][:] > 0
    with h5py.File(glob.glob(os.path.join(d, "RESULTS/dataset/*_f1.h5"))[0], "r") as h:
        u = h["u"]; sp = np.zeros(u.shape[1:4])
        for i in range(u.shape[0]):
            a = u[i].astype(np.float32); sp += np.sqrt((a * a).sum(-1))
        sp /= u.shape[0]
    f = np.concatenate([m, s, sp[..., None]], -1)       # u v w | uu vv ww uv uw vw | speed
    return dict(t=t, box=box, f=f, fl=fl, dx=t["dx_m"], pts=pd.read_csv(os.path.join(d, "points.csv")) if os.path.exists(os.path.join(d, "points.csv")) else None)


def sample(c, xs, ys, zs):
    """Fields at solver points (x, y local, z above ground); NaN outside the box."""
    f, fl, dx, (x0, x1, y0, y1, z0, z1) = c["f"], c["fl"], c["dx"], c["box"]
    nz, ny, nx = fl.shape; out = np.full((len(xs), f.shape[-1]), np.nan)
    for n, (x, y, z) in enumerate(zip(xs, ys, zs)):
        gx, gy, gz = (x - x0) / dx - 0.5, (y - y0) / dx - 0.5, (z - z0) / dx - 0.5
        i0, j0, k0 = int(math.floor(gx)), int(math.floor(gy)), int(math.floor(gz))
        acc, wsum = 0.0, 0.0
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    i, j, k = i0 + di, j0 + dj, max(k0 + dk, 0)
                    if not (0 <= i < nx and 0 <= j < ny and k < nz) or not fl[k, j, i]: continue
                    w = (1 - abs(gx - i)) * (1 - abs(gy - j)) * (1 - abs(gz - (k0 + dk)))
                    acc = acc + w * f[k, j, i]; wsum += w
        if wsum > 1e-6: out[n] = acc / wsum; continue
        k = min(max(int(round(gz)), 0), nz - 1); jj, ii = np.nonzero(fl[k])     # inside a building
        if len(ii) == 0: continue
        dd = np.hypot(ii - gx, jj - gy); q = int(np.argmin(dd))
        if dd[q] <= 3.0: out[n] = f[k, jj[q], ii[q]]
    return out


def to_exp(v, phi):
    """Solver-frame mean velocity and stresses back to the experiment frame."""
    c, s = math.cos(-phi), math.sin(-phi)
    u, w = v[:, 0] * c - v[:, 1] * s, v[:, 2]; vv = v[:, 0] * s + v[:, 1] * c
    k = 0.5 * (v[:, 3] + v[:, 4] + v[:, 5])
    return pd.DataFrame(dict(U=u, V=vv, W=w, k=k, Vs=v[:, 9], uw=v[:, 7] * c - v[:, 8] * s))


def site_ref(fam, empties):
    """Simulated approach-flow speed at the reference height, from the family's empty run."""
    e = empties[fam]; zt = e["box"][5]; prof = e["f"][..., 0]
    zc = (np.arange(prof.shape[0]) + 0.5) * e["dx"]; Uz = prof.mean((1, 2))
    zr = ZREF[fam]
    if zr <= zc[-1]: return float(np.interp(zr, zc, Uz))
    inflow = pd.read_csv(os.path.join(ROOT, f"{fam}_empty", "inflow.csv"))      # above the box: inflow shape
    zt = zc[-1]; return float(Uz[-1] * np.interp(zr, inflow.z, inflow.U) / np.interp(zt, inflow.z, inflow.U))


EXPREF = dict(D=6.65, K=2.33, M=4.08)   # reference speeds stated with the data


def exp_ref(fam):
    if fam in EXPREF: return EXPREF[fam]
    z, U, _ = B.approach(fam, B.SCALE[fam])
    return float(np.interp(ZREF[fam], z, U))


def measured(fam, wd, cfg):
    """Measured values at the points of one run, normalised (velocity / Uref, k / Uref^2)."""
    sc = B.SCALE[fam]; P = B.points(fam, wd, cfg, sc)
    if fam == "A": d = B.csv(fam, "RS-caseA.csv")
    elif fam == "B":
        d = B.csv(fam, "RS_caseB.csv"); d = d.rename(columns={"k[m2/s2]": "k"})
    elif fam == "C": d = B.csv(fam, "RS_caseC.csv"); d = d[(d["WD (deg.)"] == wd) & (d["CB"] == cfg)]
    elif fam == "D":
        d = pd.concat([B.csv(fam, "RS-T_caseD.csv").assign(src="T"), B.csv(fam, "RS-S_caseD.csv").assign(src="S", **{"WD (deg)": 0})])
        d = d[d["WD (deg)"] == wd]
    elif fam == "E": d = B.csv(fam, "RS_caseE.csv"); d = d[(d["Wind_direction"] == wd) & (d["case"] == cfg)]
    elif fam == "F":
        d = pd.concat([B.csv(fam, "RS-WT_caseF.csv").assign(src="WT"), B.csv(fam, "RS-FO_caseF.csv").assign(src="FO")]); d = d[d["WD"] == wd]
    elif fam == "K": d = B.csv(fam, "RS_caseK.csv")
    elif fam == "M": d = B.csv(fam, "RS-WT_caseM.csv"); d = d[d["WD (deg)"] == wd]
    d = d.reset_index(drop=True).replace(-999.9, np.nan)
    col = lambda *names: next((d[c].astype(float).values for c in d.columns for nm in names if c.split("(")[0].split("[")[0].strip() == nm), None)
    r = pd.DataFrame(dict(no=P.no))
    if "src" in P: r["src"] = P.src.values
    if fam in "EF":
        r["Vs"] = col("Velocity_Ratio", "U/R"); return r, P
    Ur = exp_ref(fam)
    for nm in ("U", "V", "W", "Vs"):
        v = col(nm)
        if v is not None: r[nm] = v / Ur
    if fam == "B": r["V"] = -r["V"]    # B's y axis points the other way (the model is symmetric about y = 0)
    k = col("k")
    if k is not None: r["k"] = k / Ur ** 2
    if fam == "C": r["Vs"] = col("Vs") / float(np.interp(2.0, *B.approach(fam, B.SCALE[fam])[:2]))
    return r, P


def metrics(o, p, hit=True):
    ok = np.isfinite(o) & np.isfinite(p); o, p = o[ok], p[ok]
    if len(o) < 3: return {}
    r = dict(n=int(len(o)), R=float(np.corrcoef(o, p)[0, 1]) if o.std() > 0 and p.std() > 0 else np.nan,
             FB=float(2 * (o.mean() - p.mean()) / (o.mean() + p.mean())) if abs(o.mean() + p.mean()) > 1e-9 else np.nan,
             NMSE=float(((o - p) ** 2).mean() / (o.mean() * p.mean())) if o.mean() * p.mean() > 0 else np.nan)
    pos = (o > 0) & (p > 0)
    r["FAC2"] = float(((p[pos] / o[pos] >= 0.5) & (p[pos] / o[pos] <= 2.0)).sum() / len(o))
    if hit: r["q"] = float(((np.abs(p - o) <= W_HIT * np.abs(o)) | (np.abs(p - o) <= D_HIT)).mean())
    return r


def main():
    cases = [l.strip() for l in open(os.path.join(ROOT, "cases.txt")) if l.strip()]
    empties = {c[0]: load(c) for c in cases if c.endswith("_empty")}
    empties = {k: v for k, v in empties.items() if v is not None}
    rows, af = [], []
    for fam, e in empties.items():                      # approach flow reaching the site
        zc = (np.arange(e["f"].shape[0]) + 0.5) * e["dx"]
        U = e["f"][..., 0].mean((1, 2)); su = np.sqrt(e["f"][..., 3].mean((1, 2)))
        ks = 0.5 * e["f"][..., 3:6].sum(-1).mean((1, 2))
        z, Ue, ke = B.approach(fam, B.SCALE[fam])
        ur_s, ur_e = site_ref(fam, empties), exp_ref(fam)
        keep = (z >= zc[0]) & (z <= zc[-1])
        for zz, uu, kk in zip(z[keep], Ue[keep], ke[keep]):
            af.append(dict(family=fam, z=zz, U_exp=uu / ur_e, U_sim=float(np.interp(zz, zc, U)) / ur_s,
                           k_exp=kk / ur_e ** 2, k_sim=float(np.interp(zz, zc, ks)) / ur_s ** 2,
                           sigma_u_sim=float(np.interp(zz, zc, su)) / ur_s))
    pd.DataFrame(af).to_csv(os.path.join(OUT, "approach_flow.csv"), index=False)
    for case in cases:
        if case.endswith("_empty"): continue
        c = load(case)
        if c is None: continue
        t = c["t"]; fam, wd, cfg = t["family"], t["wd"], t["config"]
        if fam not in empties: continue
        P = c["pts"]; v = sample(c, P["xs"].values, P["ys"].values, P.z.values)
        sim = to_exp(v, t["rotation_rad"]); ur = site_ref(fam, empties)
        for nm in ("U", "V", "W", "Vs", "uw"): sim[nm] /= ur
        sim["k"] /= ur ** 2
        mea, _ = measured(fam, wd, cfg)
        both = pd.concat([mea.add_suffix("_exp"), sim.add_suffix("_sim")], axis=1)
        both.insert(0, "case", case); both.to_csv(os.path.join(OUT, f"{case}.csv"), index=False)
        groups = {"all": np.ones(len(both), bool)}
        if "src_exp" in both: groups = {g: (both.src_exp == g).values for g in both.src_exp.unique()}
        for g, sel in groups.items():
            for nm in ("U", "V", "W", "Vs", "k"):
                if f"{nm}_exp" not in both: continue
                mt = metrics(both[f"{nm}_exp"].values[sel], both[f"{nm}_sim"].values[sel], hit=nm != "k")
                if mt: rows.append(dict(case=case, family=fam, wd=wd, config=cfg, dx=t["dx_m"], source=g, var=nm, **mt))
        if fam == "D":                                   # mirrored wind-direction convention
            xm, ym = B.rot(P.x.values, -P.y.values, t["rotation_rad"])
            vm = to_exp(sample(c, xm + t["domain_m"] / 2, ym + t["domain_m"] / 2, P.z.values), t["rotation_rad"])
            vm["V"] *= -1; vm["Vs"] /= ur
            for g, sel in groups.items():
                mt = metrics(both["Vs_exp"].values[sel], vm["Vs"].values[sel])
                if mt: rows.append(dict(case=case, family=fam, wd=wd, config="mirror", dx=t["dx_m"], source=g, var="Vs", **mt))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["family", "dx", "source", "var"])[["n", "q", "FAC2", "FB", "NMSE", "R"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
