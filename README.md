<div align="center">

# Windscapes

**A Global Dataset and Benchmark for Time-Resolved 3D Urban Airflow**

Shixiong Zhou · Yuxuan Yang · Huanxia Wei · Yue Cao · Haomin Wen\* · Yuxuan Liang\*

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-1d4e89?style=flat-square)](https://shixiong-zhou.github.io/Windscapes/)
[![Dataset](https://img.shields.io/badge/Dataset-ModelScope-1d4e89?style=flat-square)](https://www.modelscope.cn/datasets/ZXX0926/Windscapes)
[![Code License](https://img.shields.io/badge/Code-MIT-4b5563?style=flat-square)](LICENSE)
[![Data License](https://img.shields.io/badge/Data-CC%20BY--NC%204.0-4b5563?style=flat-square)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-4b5563?style=flat-square)](requirements.txt)

[Overview](#overview) · [Dataset](#dataset) · [Quickstart](#quickstart) · [Benchmark Results](#benchmark-results) · [Repository](#repository-layout) · [Citation](#citation)

<br>

<img src="assets/overview.png" alt="Global distribution, regional splits, simulation regimes, and inflow profiles of Windscapes" width="100%">

*Global distribution of the 60 cities across 9 regions, city-level dataset splits, held-out test regimes (Test A, B, and C), and urban vs. suburban inflow profiles.*

</div>

---

## Overview

**Windscapes** is a global, time-resolved 3D dataset and benchmark of building-resolving large-eddy simulations (LES) of urban airflow. Unlike steady-state urban wind archives or idealized periodic fluid benchmarks, Windscapes resolves real city neighborhoods under open turbulent inflow and records ten minutes of instantaneous, second-by-second 3D velocity fields.

| Cities | Neighborhoods | Simulations | Frames / Run | Resolution | Archive Size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **60** (9 regions) | **240** (1 km × 1 km) | **1,344** (1,152 meshes) | **601** (1 s interval) | **2 m** near buildings | **~2 TB** benchmark / **~19 TB** full |

**Key findings from evaluating eight neural surrogates across 576 held-out test simulations:**
- **Upwind predictability wall (128 m):** Neural surrogates outperform non-learned baselines at short horizons and transfer cleanly to unseen 45° wind directions, yet hit a sharp accuracy drop within 128 m of the open inflow face and destabilize under unseen suburban inflow shear.
- **Boundary observations help accuracy, not stability:** Providing observed upwind velocities every second cuts FM U-Net's 10–60 s error by ~40–44%, yet Transolver is the only forced neural model that remains non-divergent over all 597 s.
- **Conventional metrics miss broken temporal coherence:** Time-reversed and frame-shuffled flows score `0.000` error on mean wind, TKE, and horizontal spectra, whereas directional spatiotemporal velocity increments ($D_{\pm}$) flag them at 9–290× the natural sampling floor.
- **Short–long model-selection inversion ($\rho = -0.12$):** Short-horizon forecast accuracy correlates negatively with long-horizon turbulence fidelity, causing short-horizon selection to incur a mean regret of `43.21` across all 12 held-out test cities.

This repository contains the complete code for city/tile geometry construction, GPU simulation and verification, benchmark preparation, model training, evaluation, and wind-tunnel validation.

---

## Dataset

The dataset is hosted on ModelScope at **[`ZXX0926/Windscapes`](https://www.modelscope.cn/datasets/ZXX0926/Windscapes)**. All splits are strictly partitioned at the city level to prevent geometric leakage.

| Split | Cities | Neighborhoods | Wind Directions | Inflow Profile | Simulations |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **Train** | 43\* | 172 | 0°, 90°, 180°, 270° | Urban ($z_0 = 0.5\text{ m}$) | 688 |
| **Validation** | 5 | 20 | 0°, 90°, 180°, 270° | Urban ($z_0 = 0.5\text{ m}$) | 80 |
| **Test A** (unseen cities) | 12 | 48 | 0°, 90°, 180°, 270° | Urban ($z_0 = 0.5\text{ m}$) | 192 |
| **Test B** (oblique winds) | 12 | 48 | 45°, 135°, 225°, 315° | Urban ($z_0 = 0.5\text{ m}$) | 192 |
| **Test C** (suburban shear) | 12 | 48 | 0°, 90°, 180°, 270° | Suburban ($z_0 = 0.1\text{ m}$) | 192 |
| **Total** | **60** | **240** | **1,152 unique meshes** | — | **1,344** |

*\*Includes the four calibration cities (Tokyo, New York, Amsterdam, Accra; 64 simulations) pinned to training. Twelve representative cases are also augmented with three additional turbulence seeds (36 runs) to measure finite-window sampling uncertainty.*

### Download

Download a single Munich test simulation (8 m trajectory, ~1.4 GB) to try the data loader:

```bash
pip install modelscope
modelscope download --dataset ZXX0926/Windscapes \
    --include "seq8/munich_689_5339_a090_urb_s1049.h5" --local_dir "$WINDSCAPES_DATA"
```

Download the full benchmark package without the 17 TB raw archive (~2 TB):

```bash
modelscope download --dataset ZXX0926/Windscapes \
    --exclude "raw/*" --local_dir "$WINDSCAPES_DATA"
```

### Directory Layout

The benchmark code reads from the directory specified by `WINDSCAPES_DATA`:

```text
$WINDSCAPES_DATA/
├── manifest.csv          # One row per simulation: city, tile, angle, inflow, seed, split, name
├── manifest_seeds.csv    # 36 repeated-seed simulations for sampling-floor estimation
├── city_split.json       # City assignments across train / val / test
├── splits/               # Case lists: test.txt, val24.txt, val12.txt, val8.txt, seeds.txt
├── seq8/<case>.h5        # 8 m velocity trajectories: u (601, 25, 125, 125, 3), fluid8 (25, 125, 125)
├── stats/<case>.h5       # Time-averaged velocity and Reynolds stresses on 4 m and 8 m grids
├── geom/<geometry>.npy   # 2 m building heightmap of the full 2,280 m domain
├── geom/<geometry>.json  # Tile center, rotation angle, and UTM projection metadata
└── raw/<case>/           # Optional (~17 TB): native 4 m frames (f2.h5), 2 m stats (stats.h5), solver deck
```

### Reading a Trajectory

```python
import h5py

with h5py.File("seq8/munich_689_5339_a090_urb_s1049.h5", "r") as f:
    u = f["u"][:]           # (601, 25, 125, 125, 3) float16 velocity (u, v, w) in m/s
    fluid = f["fluid8"][:]  # (25, 125, 125) fluid fraction in [0, 1]
```

---

## Quickstart

### Installation

Python 3.10 or newer is required:

```bash
pip install -r requirements.txt
```

> The geometry preprocessing scripts also use DuckDB's `spatial` extension, which DuckDB installs automatically on first use.

### Benchmark Tasks

All three tasks share one interface on `seq8` at 1 s intervals: models receive 4 consecutive 8 m velocity frames together with the fluid fraction, height above ground, and inflow roughness, and roll out autoregressively.

| Task | Horizon | Input & Conditioning | Primary Metrics |
| :--- | :---: | :--- | :--- |
| **Task 1 · Open-Domain Forecasting** | 120 s | 4 initial frames (10 start times / case) | VRMSE, CRPS, horizontal spectra, divergence |
| **Task 2 · Boundary-Driven Emulation** | 597 s | 4 frames + true 16 m upwind strip every 1 s | VRMSE (1–597 s), Task 3 statistics, survival |
| **Task 3 · Turbulence Generation** | 597 s | 4 initial frames (free rollout) | $D_{\pm}$, $W_1$, asymmetry, mean/TKE, spectra, corr., gusts |

### Train and Evaluate One Model

Run from `benchmark/`:

```bash
export WINDSCAPES_DATA=/path/to/windscapes
export WINDSCAPES_RUNS=/path/to/runs

# 1. Train a 3D U-Net surrogate (6 h budget)
python3 train.py --model unet --noise 0.03 --hours 6 --batch 4 \
    --out "$WINDSCAPES_RUNS/runs/unet"

# 2. Precompute reference statistics (once)
python3 rollout.py --truth --out "$WINDSCAPES_RUNS/eval/truth"

# 3. Evaluate Task 1 (forecasting) and Task 3 (597 s turbulence generation)
python3 rollout.py --task 1 --ckpt "$WINDSCAPES_RUNS/runs/unet/best.pt" \
    --out "$WINDSCAPES_RUNS/eval/t1/unet"
python3 rollout.py --task 3 --ckpt "$WINDSCAPES_RUNS/runs/unet/best.pt" \
    --out "$WINDSCAPES_RUNS/eval/t3/unet"
python3 downstream.py --pred "$WINDSCAPES_RUNS/eval/t3/unet" \
    --truth "$WINDSCAPES_RUNS/eval/truth" \
    --out "$WINDSCAPES_RUNS/eval/metrics/t3_unet.csv"
```

**Supported model options (`benchmark/models.py`):**
- Base architectures (`models.ARCHS`): `unet`, `dilresnet`, `fno`, `ffno`, `transolver`, `factformer`
- Generative wrappers: prefix `fm_` for conditional flow matching (`fm_unet`), `pr_` for PDE-Refiner (`pr_unet`)
- Boundary-driven emulation (Task 2): add `--forced` to `train.py` and `--task 2` to `rollout.py`
- Non-learned baselines: pass `--baseline persistence` or `--baseline advection` in place of `--ckpt`

### Full Multi-GPU Reproduction

The complete study (hyperparameter sweeps, validation selection, free and forced training, test rollouts, temporal controls, and seed floor) runs through a shared file-based task queue across one or more GPU nodes:

```bash
cd benchmark
python3 gen_tasks.py > tasks.txt
bash run_queue.sh tasks.txt 8
python3 summarize.py "$WINDSCAPES_RUNS" > tables.md
```

---

## Benchmark Results

<img src="assets/predictability.png" alt="Task 1 predictability decay, 128 m inflow wall, Test A/B/C regime split, and Task 2 rollout survival" width="100%">

*Summary across 576 held-out simulations: (a) Task 1 VRMSE over 1–120 s, (b) 10 s error vs. distance from the open inflow face, (c) regime shift across Test A, B, and C, and (d) Task 2 non-divergent survival over 597 s.*

### Task 1 & Task 2 Leaderboard (576 Test Simulations)

Lower is better across all columns. **Bold** indicates the best result per column. Columns **A**, **B**, and **C** report Task 1 VRMSE at 10 s by test regime.

| Model | T1 1 s | T1 5 s | T1 10 s | T1 60 s | CRPS | A (Cities) | B (45°) | C (Suburb) | T1 Div. | T2 10 s | T2 60 s | T2 597 s | T2 Div. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Persistence* | 0.313 | 0.670 | 0.787 | 0.951 | 0.1024 | 0.806 | 0.805 | 0.751 | **0.0%** | — | — | — | — |
| *Advection* | 0.189 | 0.577 | 0.727 | **0.915** | 0.0944 | 0.744 | 0.744 | 0.692 | **0.0%** | 0.712 | 0.887 | **0.892** | **0.0%** |
| **FM U-Net** | **0.068** | **0.191** | **0.360** | 1.306 | **0.0321** | 0.242 | 0.241 | **0.596** | 36.0% | **0.202** | **0.791** | 2.890 | 99.8% |
| 3D U-Net | 0.092 | 0.258 | 0.448 | 1.577 | 0.0494 | **0.203** | **0.202** | 0.940 | 34.3% | 0.638 | 1.960 | 3.652 | 37.2% |
| PDE-Refiner | 0.112 | 0.321 | 0.550 | 2.685 | 0.0612 | 0.230 | 0.230 | 1.191 | 60.1% | 0.333 | 0.992 | 67.06 | 56.8% |
| Transolver | 0.203 | 0.494 | 0.774 | 17.57 | 0.0931 | 0.324 | 0.324 | 1.673 | 36.1% | 0.557 | 1.542 | 1.825 | **0.0%** |
| FNO | 0.256 | 0.395 | 0.819 | 265.6 | 0.0860 | 0.845 | 0.844 | 0.769 | 100% | 0.926 | 155.4 | NaN | 100% |
| FactFormer | 0.229 | 0.559 | 0.875 | 8.409 | 0.1099 | 0.400 | 0.399 | 1.826 | 35.0% | 4.154 | 20.95 | 1.3×10³ | 100% |
| Dil-ResNet | 0.244 | 0.634 | 1.082 | 15.29 | 0.1374 | 0.272 | 0.272 | 2.701 | 33.4% | 1.255 | 6.305 | ∞ | 42.4% |
| F-FNO | 0.566 | 1.588 | 3.150 | 2.5×10³ | 0.3356 | 0.309 | 0.308 | 8.834 | 34.8% | 1.430 | 34.80 | ∞ | 38.4% |

<details>
<summary><strong>Task 3: 597 s Long-Term Turbulence Statistics &amp; Temporal-Coherence Controls</strong></summary>

<br>

Time-reversed and frame-shuffled trajectories score `0.000` on mean velocity, TKE, and horizontal spectra, while directional increments ($D_{\pm}$, asymmetry, $W_1$) immediately expose temporal corruption above the repeated-seed sampling floor.

| Model or Control | Div. | Mean err. | TKE err. | D± (28 m) | D± (60 m) | Asym. (28 m) | W1 (28 m) | Spec. (28 m) | Corr. (28 m) | Gust (12 m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Half-window floor* | — | — | — | 0.248 | 0.239 | 0.007 | 0.016 | 0.024 | 0.025 | 0.135 |
| *Repeated-seed floor* | 0.0% | 0.058 | 0.175 | 0.184 | 0.171 | 0.007 | 0.016 | 0.019 | 0.030 | 0.131 |
| *Time-reversed control* | 0.0% | `0.000` | `0.000` | **2.188** | **4.702** | **1.433** | **0.342** | `0.000` | **0.228** | `0.000` |
| *Frame-shuffled control* | 0.0% | `0.000` | `0.000` | **5.106** | **11.59** | **0.717** | **0.734** | `0.000` | **0.500** | 0.151 |
| **Advection** | **0.0%** | **0.190** | **0.995** | **1.371** | **1.907** | 0.713 | **0.199** | **0.233** | **0.179** | **0.421** |
| FM U-Net | 100% | 0.242 | 23.89 | 72.03 | 103.9 | 0.565 | 0.309 | 0.528 | 0.358 | 1.087 |
| Transolver | 97.6% | 9.588 | 1.8×10³ | 811.0 | 1.7×10³ | 0.705 | 0.782 | 2.139 | 0.422 | 18.50 |
| FactFormer | 49.3% | 3.459 | 1.6×10³ | 1.0×10³ | 2.5×10³ | 0.602 | 0.978 | 1.587 | 0.367 | 8.516 |
| F-FNO | 38.2% | 5.403 | 820.8 | 1.9×10³ | 2.7×10³ | **0.226** | 0.765 | 1.984 | 0.218 | 7.938 |
| 3D U-Net | 49.5% | 2.034 | 575.8 | 4.1×10³ | 1.8×10⁴ | 0.348 | 5.107 | 1.274 | 0.238 | 6.988 |
| Dil-ResNet | 38.7% | 2.823 | 2.3×10³ | 4.3×10³ | 1.2×10⁴ | 0.508 | 1.076 | 1.555 | 0.217 | 7.908 |
| FNO | 100% | 10.38 | 4.8×10³ | 8.4×10³ | 2.1×10⁴ | 0.736 | 1.286 | 3.444 | 0.223 | 19.90 |
| PDE-Refiner | 99.8% | 4.093 | 443.1 | 8.9×10³ | 1.9×10⁴ | 0.714 | 13.43 | 2.461 | 0.313 | 9.810 |

</details>

---

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| [`geometry/`](geometry/) | 60-city inventory, GlobalBuildingAtlas indexing, morphology & terrain screening, farthest-point tile selection, split manifest, rotated 2 m heightmaps, STL meshing, and solver decks |
| [`simulation/`](simulation/) | Multi-GPU node workers for the LatticeUrbanWind solver and automated post-simulation physical acceptance checks (`qa_case.py`) |
| [`benchmark/`](benchmark/) | Benchmark shard builder (`prep_bench.py`), PyTorch data loader (`data.py`), neural architectures (`models.py`), training, rollouts, directional metrics, temporal controls, seed floor, and table summaries |
| [`validation/`](validation/) | Full-scale setup and quantitative evaluation against eight Architectural Institute of Japan (AIJ) wind-tunnel benchmark families (`A, B, C, D, E, F, K, M`) |

---

## Rebuilding the Dataset & Validation

<details>
<summary><strong>Step-by-step dataset reconstruction pipeline (from GlobalBuildingAtlas &amp; LES solver)</strong></summary>

<br>

The geometry scripts write intermediate files to `WINDSCAPES_WORK` and cache source downloads under `WINDSCAPES_RAW`.

```bash
# 1. Index GlobalBuildingAtlas files at pinned revisions
python3 geometry/gba_index.py

# 2. Extract buildings and compute morphology, terrain relief, and coverage across all 60 cities
bash geometry/run_cities.sh

# 3. Select 4 tiles per city via farthest-point sampling and assign city-level splits
python3 geometry/select_tiles.py
python3 geometry/make_manifest.py

# 4. Export rotated 2 m heightmaps, STL meshes, and per-case solver inputs
bash geometry/export_geometry.sh GEOM
python3 geometry/make_cases.py manifest.csv GEOM CASES

# 5. Run LES simulations across node GPUs (set LUW_BIN to the LatticeUrbanWind executable)
#    Each finished case is accepted only after simulation/qa_case.py passes.
bash simulation/run_node.sh CASES/cases.txt

# 6. Build the coarsened benchmark archive (seq8/, stats/, geom/)
WINDSCAPES_CASES=CASES python3 benchmark/prep_bench.py "$WINDSCAPES_DATA" 16
```

Simulations use the LatticeUrbanWind solver backed by CoolLBM. A 1 km district with a 100 m nesting interface takes roughly 20 minutes on one NVIDIA H200 GPU.

</details>

<details>
<summary><strong>AIJ wind-tunnel validation scripts</strong></summary>

<br>

`validation/build.py` constructs full-scale setups for AIJ wind-tunnel benchmark families A, B, C, D, E, F, K, and M on the production grid, and `validation/extract.py` compares simulated velocities against wind-tunnel measurements (R = 0.958–0.974 on canonical building cases; FAC2 = 0.904 on real urban districts). Both scripts accept the local AIJ reference data folder as their first argument.

</details>

---

## Citation

If you use Windscapes in your research, please cite:

```bibtex
@misc{zhou2026windscapes,
  title  = {Windscapes: A Global Dataset and Benchmark for
            Time-Resolved 3D Urban Airflow},
  author = {Zhou, Shixiong and Yang, Yuxuan and Wei, Huanxia and
            Cao, Yue and Wen, Haomin and Liang, Yuxuan},
  year   = {2026}
}
```

## License & Contact

- **Code:** Released under the [MIT License](LICENSE).
- **Dataset:** Released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Building polygons originating from the OpenStreetMap portion of GlobalBuildingAtlas also carry ODbL attribution, and per-building source provenance is preserved.
- **Corresponding authors:** Haomin Wen (`wenhaomin.whm@gmail.com`) and Yuxuan Liang (`yuxuanliang@hkust-gz.edu.cn`).
