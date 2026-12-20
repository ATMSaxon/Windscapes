# Check a finished case and accept it only if the output is complete and sane.
# Usage: qa_case.py <case dir> [solver exit code]
# Writes <case>/qa.json; on success also <case>/done (the marker the worker and reap.sh use)
# and removes the full-domain final VTK files after recording their density statistics.
# Every frame of the dataset file is read. Exit 0 = accepted, 1 = rejected.
import glob, json, os, re, sys
import h5py, numpy as np
d = sys.argv[1]
case = json.load(open(f"{d}/case.json")); deck = open(f"{d}/conf.luwpf").read()
tile = json.load(open(f"{d}/tile.json"))
log = open(f"{d}/run.log", errors="ignore").read()
q = dict(name=case["name"], problems=[])
def bad(msg): q["problems"].append(msg)

# 1. solver exit, synthetic inflow active, last step reached
if len(sys.argv) > 2 and sys.argv[2] != "0": bad(f"solver exit code {sys.argv[2]}")
if "VK inlet        | active" not in log: bad("synthetic inflow not active")
steps = case["steps"]
if f"{steps}/{steps}" not in log: bad("last step not reached")

# expected layout, from the deck's output box and the lattice spacing
dx = float(tile["dx_m"])
box = [float(v) for v in re.search(r"dataset_output_box_m = \[([^\]]*)\]", deck).group(1).split(",")]
lv = sorted(int(v) for v in re.findall(r"\d+", case["levels"]))
block = max(lv)
native = [int(round((box[2 * i + 1] - box[2 * i]) / dx)) // block * block for i in (2, 1, 0)]    # nz, ny, nx
step0 = int(round(case["spinup_s"] / case["dt_s"])); stride = int(round(case["interval_s"] / case["dt_s"]))
frames = int(round(case["sample_s"] / case["interval_s"])) + 1
vmax = 4.0 * case["u100_ms"]
q.update(expect_native=native, expect_frames=frames)

# 2. dataset files: exact shape, step and time axes, every frame finite and below vmax
tmean = {}
for f in lv:
    p = glob.glob(f"{d}/RESULTS/dataset/*_f{f}.h5")
    if len(p) != 1: bad(f"f{f}: {len(p)} files"); continue
    try:
        with h5py.File(p[0], "r") as h:
            shape = tuple(n // f for n in native)
            u = h["u"]; st = h["step"][:]; t = h["time_s"][:]; ff = h["fluid_fraction"][:]
            q[f"f{f}_shape"] = list(u.shape)
            if u.shape != (frames, *shape, 3) or u.dtype != np.float16: bad(f"f{f}: u {u.shape} {u.dtype}, expected {(frames, *shape, 3)} float16")
            if ff.shape != shape or not ((ff >= 0) & (ff <= 1)).all() or not (ff > 0).any(): bad(f"f{f}: fluid_fraction {ff.shape}")
            if not np.array_equal(st, step0 + stride * np.arange(frames, dtype=np.uint64)): bad(f"f{f}: step axis {st[:1]}..{st[-1:]} ({len(st)})")
            if len(t) != frames or not np.allclose(t, st * case["dt_s"], atol=1e-6): bad(f"f{f}: time axis ({len(t)} values)")
            if not q["problems"]:
                nonfinite, speed, acc = 0, 0.0, np.zeros(u.shape[1:], np.float64)
                for i in range(u.shape[0]):
                    a = u[i].astype(np.float32)
                    nonfinite += int((~np.isfinite(a)).sum())
                    speed = max(speed, float(np.nanmax(np.sqrt((a * a).sum(-1)))))
                    acc += a
                tmean[f] = (acc / u.shape[0], ff)
                q[f"f{f}_max_speed"] = speed; q[f"f{f}_nonfinite"] = nonfinite
                if nonfinite: bad(f"f{f}: {nonfinite} non-finite values")
                if speed > vmax: bad(f"f{f}: max speed {speed:.1f} m/s")
    except Exception as e:
        bad(f"f{f}: cannot read ({e})")

# 3. time statistics at full resolution: layout, sample count, finite, covariance bounds,
#    and the fluid-weighted block mean of the native mean against the time mean of each level
p = glob.glob(f"{d}/RESULTS/dataset/*_stats.h5")
if len(p) != 1: bad(f"statistics: {len(p)} files")
else:
    try:
        with h5py.File(p[0], "r") as h:
            m = h["mean"][:]; s = h["stress"][:]; fl = h["fluid"][:]
            n_s = int(h.attrs["n_samples"][0]); t0 = float(h.attrs["time_first_s"][0]); t1 = float(h.attrs["time_last_s"][0])
        q["stats_n_samples"] = n_s
        if m.shape != (*native, 3) or s.shape != (*native, 6) or fl.shape != tuple(native): bad(f"statistics: shapes {m.shape} {s.shape} {fl.shape}")
        elif not np.isin(fl, (0, 1)).all(): bad("statistics: fluid mask not 0/1")
        else:
            if n_s != frames: bad(f"statistics: {n_s} samples, expected {frames}")
            if abs(t0 - step0 * case["dt_s"]) > 1e-3 or abs(t1 - (step0 + stride * (frames - 1)) * case["dt_s"]) > 1e-3: bad(f"statistics: window {t0}..{t1}")
            if not (np.isfinite(m).all() and np.isfinite(s).all()): bad("statistics: non-finite values")
            w = fl > 0; sv = s[w].astype(np.float64)
            q["stats_min_normal_stress"] = float(sv[:, :3].min())
            if sv[:, :3].min() < -1e-4: bad(f"statistics: negative normal stress {sv[:, :3].min():.5f}")
            cs = [(3, 0, 1), (4, 0, 2), (5, 1, 2)]
            viol = sum(int((sv[:, k] ** 2 > np.maximum(sv[:, a], 0) * np.maximum(sv[:, b], 0) + 1e-6).sum()) for k, a, b in cs)
            q["stats_cauchy_schwarz_violations"] = viol
            if viol: bad(f"statistics: {viol} cells with |cov| above sqrt of the variances")
            for f, (tm, ff) in tmean.items():
                nz, ny, nx = (n // f for n in native)
                wf = fl.reshape(nz, f, ny, f, nx, f).sum((1, 3, 5)).astype(np.float64)
                if not np.allclose(wf / f ** 3, ff, atol=1e-6): bad(f"f{f}: fluid fraction differs from the native mask"); continue
                bm = (m * fl[..., None]).reshape(nz, f, ny, f, nx, f, 3).sum((1, 3, 5)) / np.maximum(wf, 1)[..., None]
                diff = float(np.abs(bm - tm)[wf > 0].max())
                q[f"f{f}_vs_stats_max_abs_diff"] = diff
                if diff > 0.05: bad(f"f{f}: time mean differs from the statistics block mean by {diff:.3f} m/s")
    except Exception as e:
        bad(f"statistics: cannot read ({e})")

# 4. density of the final full-domain field over fluid cells. Solid cells keep the
#    reference density (1.225 kg/m3) exactly and are left out.
rho = glob.glob(f"{d}/RESULTS/vtk/*_raw_rho-*.vtk")
if len(rho) != 1: bad(f"final density field: {len(rho)} files")
else:
    try:
        with open(rho[0], "rb") as fh:
            dims = dt = None
            for _ in range(20):
                l = fh.readline()
                if not l: break
                l = l.decode(errors="ignore").strip()
                if l.startswith("DIMENSIONS"): dims = [int(v) for v in l.split()[1:]]
                if l.startswith("SCALARS"): dt = ">f4" if l.split()[2] == "float" else ">f8"
                if l.startswith("LOOKUP_TABLE"): break
            if dims is None or dt is None: raise ValueError("header incomplete")
            n = dims[0] * dims[1] * dims[2]
            a = np.fromfile(fh, dtype=dt, count=n)
        if a.size != n: raise ValueError(f"{a.size} of {n} values")
        if not np.isfinite(a).all(): raise ValueError("non-finite density")
        fluid = (a != 0) & (np.abs(a - 1.225) > 1e-6)
        r = a[fluid] / 1.225 - 1.0
        q.update(rho_fluid_cells=int(fluid.sum()), rho_mean_rel=float(r.mean()), rho_min_rel=float(r.min()), rho_max_rel=float(r.max()))
        if abs(q["rho_mean_rel"]) > 0.01: bad(f"mean density off by {q['rho_mean_rel']:.4f}")
    except Exception as e:
        bad(f"final density field: {e}")

q["accepted"] = not q["problems"]
json.dump(q, open(f"{d}/qa.json", "w"), indent=1)
if q["accepted"]:
    for f in glob.glob(f"{d}/RESULTS/vtk/*.vtk"): os.remove(f)
    for f in glob.glob(f"{d}/proj_temp/*.stl"): os.remove(f)
    open(f"{d}/done", "w").close()
print(d, "accepted" if q["accepted"] else "rejected: " + "; ".join(q["problems"]))
sys.exit(0 if q["accepted"] else 1)
