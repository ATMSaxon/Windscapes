# Write conf.luwpf, wind_bc/profile.dat and an empty RESULTS/ for an exported tile.
# The wind always blows along +x in the solver (deck angle 270); other directions
# come from rotating the geometry in export_tile.py.
# Inflow profiles (shifted log law, same speed at 100 m for both):
#   urban     z0 = 0.5 m, u* = 0.70 m/s, synthetic TI 0.15
#   suburban  z0 = 0.1 m, u* chosen to match U(100 m), synthetic TI 0.12
# Validation cases replace the log law with a measured approach-flow profile (--profile, columns z U
# in metres and m/s at full scale) and may set a constant fluctuation amplitude (--vk-sigma, m/s)
# and an output box other than the tile (--box x0,x1,y0,y1,top).
# The ground wall-model roughness is separate: the buildings that the inflow z0
# stands for are resolved, so the resolved ground keeps the framework default.
# Grid: the geometry's dx (2 m) is the finest cell. With --nest heights the solver
# runs a vertically nested hierarchy whose base cell is 2 dx (one height) or 4 dx
# (two heights), refined to dx below the lowest height; without --nest it is a
# uniform dx grid. The base time step keeps dx_base / dt = 144 m/s.
import argparse, json, math, os
ap = argparse.ArgumentParser()
ap.add_argument("tile_dir")
ap.add_argument("--inflow", choices=["urban", "suburban"], default="urban")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--height", type=float, default=0.0, help="domain height above ground; 0 = max(400, 3 x H_max) rounded up to 8 m, at most 640 m")
ap.add_argument("--speed-scale", type=float, default=1.0, help="multiplies the inflow profile (wind-speed similarity check only)")
ap.add_argument("--dt", type=float, default=0.0, help="base time step; 0 = base cell / 144 m/s")
ap.add_argument("--nest", default="auto", help="nesting heights above ground in m, comma separated; empty = uniform grid; "
               "auto = one height at max(100, 1.25 x H_max) rounded up to 8 m, so every roof lies in the fine grid")
ap.add_argument("--spinup", type=float, default=900.0); ap.add_argument("--sample", type=float, default=600.0)
ap.add_argument("--interval", type=float, default=1.0); ap.add_argument("--box-top", type=float, default=200.0)
ap.add_argument("--levels", default="2"); ap.add_argument("--diag", type=float, default=10.0)
ap.add_argument("--profile", default=""); ap.add_argument("--vk-sigma", type=float, default=0.0)
ap.add_argument("--box", default="")
a = ap.parse_args()

URBAN_Z0, URBAN_USTAR, KAPPA = 0.5, 0.70, 0.41
def u_log(z, z0, ustar): return ustar / KAPPA * math.log((z + z0) / z0)
u100 = u_log(100.0, URBAN_Z0, URBAN_USTAR)
if a.inflow == "urban": z0, ustar, ti = URBAN_Z0, URBAN_USTAR, 0.15
else: z0, ti = 0.1, 0.12; ustar = u100 * KAPPA / math.log((100.0 + z0) / z0)
ustar *= a.speed_scale
prof = None
if a.profile:
    import numpy as np
    prof = np.loadtxt(a.profile, delimiter=",", skiprows=1, usecols=(0, 1))
def u_in(z):
    if prof is None: return u_log(z, z0, ustar)
    return float(np.interp(z, prof[:, 0], prof[:, 1]))

m = json.load(open(os.path.join(a.tile_dir, "tile.json")))
name = m["name"]
D, base, dx = m["domain_m"], m["base_height_m"], m["dx_m"]; bx = m["tile_box_local_m"]
nest = ([max(100.0, 8.0 * math.ceil(1.25 * m["h_max_m"] / 8.0))] if a.nest == "auto"
        else [float(v) for v in a.nest.split(",") if v.strip()])
cell = dx * 2 ** len(nest)
a.dt = a.dt if a.dt > 0 else cell / 144.0
height = a.height if a.height > 0 else min(640.0, 8.0 * math.ceil(max(400.0, 3.0 * m["h_max_m"]) / 8.0))
sponge = 200.0
os.makedirs(os.path.join(a.tile_dir, "wind_bc"), exist_ok=True); os.makedirs(os.path.join(a.tile_dir, "RESULTS"), exist_ok=True)
# 0.5 m spacing through the domain and the top sponge, so that the solver's
# Hermite interpolation stays on the log law near the ground.
z_top = height + sponge + 50.0
with open(os.path.join(a.tile_dir, "wind_bc", "profile.dat"), "w") as f:
    f.write("z U\n")
    for k in range(int(z_top / 0.5) + 1):
        z = 0.5 * k
        f.write("%.1f %.5f\n" % (z, u_in(z)))
u_max = max(u_in(0.5 * k) for k in range(int(z_top / 0.5) + 1)); u_limit = cell * 0.1 / a.dt
if u_max > u_limit: raise SystemExit(f"{name}: profile max {u_max:.2f} m/s exceeds lattice limit {u_limit:.2f} m/s")
nsteps = int(round((a.spinup + a.sample) / a.dt))
uc = u_in(100.0) if prof is not None else u_log(100.0, URBAN_Z0, URBAN_USTAR) * a.speed_scale
if a.box: bx = [float(v) for v in a.box.split(",")[:4]]; a.box_top = float(a.box.split(",")[4])
deck = f"""// LUW profile deck, generated from tile.json
casename = {name}
datetime = 20261212000000
si_x_cfd = [0.000000, {D:.6f}]
si_y_cfd = [0.000000, {D:.6f}]
si_z_cfd = [0.000000, {height + base:.6f}]
base_height = {base:g}
angle = [270]
cfd_solver = "coollbm"
n_gpu = [1, 1, 1]
mesh_control = "cell_size"
cell_size = {cell:g}
validation = pass
unsteady_output = 0
research_output = 0
run_nstep = {nsteps}
lbm_time_step_s = {a.dt:.10f}
culbm_velocity_set = D3Q19
culbm_ddf_storage = FP16C
culbm_sgs_enable = true
culbm_wall_model = true
culbm_wall_model_z0_ground_m = 0.03
culbm_wall_model_z0_building_m = 0.01
enable_buffer_nudging = true
buffer_thickness_m = {m['clear_m']:g}
buffer_tau_s = 300.0
enable_top_sponge = true
sponge_thickness_m = {sponge:g}
sponge_tau_s = 120.0
vk_inlet_enable = true
vk_inlet_ti = {0 if a.vk_sigma > 0 else ti:g}
vk_inlet_sigma = {a.vk_sigma:g}
vk_inlet_l = 100
vk_inlet_uc = {uc:.4f}
vk_inlet_nmodes = 256
vk_inlet_seed = {a.seed}
vk_inlet_face_mode = INFLOW_BY_VELOCITY
dataset_output = true
dataset_output_box_m = [{bx[0]:g}, {bx[1]:g}, {bx[2]:g}, {bx[3]:g}, 0, {a.box_top:g}]
dataset_output_levels = [{a.levels}]
dataset_output_interval_s = {a.interval:g}
dataset_output_start_s = {a.spinup:g}
dataset_output_statistics = true
flow_diagnostics_interval_s = {a.diag:g}
"""
if nest: deck += f"cuda_vertical_nesting_agl = [{', '.join(f'{h:g}' for h in nest)}]\n"
open(os.path.join(a.tile_dir, "conf.luwpf"), "w").write(deck)
case = dict(name=name, inflow=a.inflow if prof is None else a.profile, z0_inflow_m=z0, ustar_ms=ustar, u100_ms=u_in(100.0),
            vk_ti=0 if a.vk_sigma > 0 else ti, vk_sigma_ms=a.vk_sigma, vk_l_m=100.0, vk_uc_ms=uc,
            seed=a.seed, domain_height_m=height, sponge_m=sponge, dt_s=a.dt, steps=nsteps, spinup_s=a.spinup,
            sample_s=a.sample, interval_s=a.interval, levels=a.levels, speed_scale=a.speed_scale, cell_m=cell, nest_m=nest)
json.dump(case, open(os.path.join(a.tile_dir, "case.json"), "w"), indent=1)
print(name, "H %.0f m, steps %d, U(100) %.2f, U_max %.2f m/s (limit %.2f)" % (height, nsteps, case["u100_ms"], u_max, u_limit))
