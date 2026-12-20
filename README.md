# Windscapes

Windscapes is a dataset and benchmark of time-resolved, building-resolving large-eddy simulations of urban wind. It holds 1,344 simulations over 240 tiles of 1 km by 1 km in 60 cities, and it defines three tasks for neural surrogates: open-domain forecasting, boundary-driven emulation and long-horizon turbulence generation. This repository has the code that builds the geometry, runs and checks the simulations, prepares the benchmark files, and trains and scores the baselines.

## Repository layout

| Folder | Contents |
| --- | --- |
| `geometry/` | City list, GlobalBuildingAtlas buildings, tile morphology and terrain screening, tile selection, the case manifest, and the solver input of every case |
| `simulation/` | Worker that runs the cases on GPUs with the LatticeUrbanWind solver, and the acceptance check of every finished case |
| `benchmark/` | Benchmark files from the simulations, data loader, baseline networks, training, rollouts, metrics, temporal controls, seed floor, model selection and result tables |
| `validation/` | Full-scale set-up of the Architectural Institute of Japan wind-tunnel cases and the comparison with their measurements |

Python 3.10 or newer is needed. Install the packages with

    pip install -r requirements.txt

The geometry scripts also use the DuckDB `spatial` extension, which DuckDB downloads on first use.

## Data

The dataset is on ModelScope at `ZXX0926/Windscapes`. The benchmark code reads it from the folder named by `WINDSCAPES_DATA`:

    $WINDSCAPES_DATA/
        manifest.csv        one row per simulation: city, tile, wind angle, inflow, seed, split, name
        manifest_seeds.csv  the 36 repeated-seed simulations
        city_split.json     the cities of each split
        splits/             case lists: test.txt, val24.txt, val12.txt, val8.txt, seeds.txt
        seq8/<case>.h5      601 velocity frames at 1 s on the 8 m grid, (601, 25, 125, 125, 3)
        stats/<case>.h5     time mean and Reynolds stresses on the 4 m and 8 m grids
        geom/<geometry>.npy 2 m heightmap of the full 2,280 m domain
        geom/<geometry>.json tile position, rotation and projection
        raw/<case>/         native 4 m trajectories (f2.h5), 2 m statistics (stats.h5) and solver input

The benchmark needs everything except `raw/`, about 2 TB. The `raw/` folder adds about 17 TB.

To download only the 8 m trajectories of one case:

    modelscope download --dataset ZXX0926/Windscapes \
        --include "seq8/munich_689_5339_a090_urb_s1049.h5" --local_dir $WINDSCAPES_DATA

## Running the benchmark

The tasks share one interface. A model sees four consecutive 8 m velocity frames together with the fluid fraction, the height above ground and the inflow roughness, and it predicts the next frame. Each task is scored as follows.

1. Task 1 rolls out for 120 s from 10 start times per test case and is scored by VRMSE, CRPS, spectra and divergence.
2. Task 2 rolls out for 597 s, and the two upstream 8 m columns are replaced by the simulation every second.
3. Task 3 rolls out freely for 597 s and is scored on turbulence statistics against the simulation, including directional space-time increments, the moving-observer Wasserstein distance, time-lag correlations, spectra and gusts.

Single steps, run from `benchmark/`:

    export WINDSCAPES_DATA=/path/to/windscapes WINDSCAPES_RUNS=/path/to/runs
    python3 train.py --model unet --noise 0.03 --hours 6 --batch 4 --out $WINDSCAPES_RUNS/runs/unet
    python3 rollout.py --truth --out $WINDSCAPES_RUNS/eval/truth
    python3 rollout.py --task 1 --ckpt $WINDSCAPES_RUNS/runs/unet/best.pt --out $WINDSCAPES_RUNS/eval/t1/unet
    python3 rollout.py --task 3 --ckpt $WINDSCAPES_RUNS/runs/unet/best.pt --out $WINDSCAPES_RUNS/eval/t3/unet
    python3 downstream.py --pred $WINDSCAPES_RUNS/eval/t3/unet --truth $WINDSCAPES_RUNS/eval/truth \
        --out $WINDSCAPES_RUNS/eval/metrics/t3_unet.csv

`models.ARCHS` lists the networks (`unet`, `fno`, `ffno`, `dilresnet`, `transolver`, `factformer`). The prefix `fm_` trains a conditional flow-matching model and `pr_` trains a PDE-Refiner around one of them, and `--forced` trains the Task 2 version. `--baseline persistence` and `--baseline advection` replace `--ckpt` with the non-learned references.

The full study runs as a task queue. First, `gen_tasks.py` writes every step of the study: the hyperparameter sweeps scored on validation cases, the selection, the final training of free and forced models, the test rollouts, the metrics, the temporal controls and the seed floor. Second, `run_queue.sh` starts one worker per GPU, and workers on several nodes can share the queue. Third, `summarize.py` writes the result tables.

    python3 gen_tasks.py > tasks.txt
    bash run_queue.sh tasks.txt 8
    python3 summarize.py $WINDSCAPES_RUNS > tables.md

## Rebuilding the dataset

The geometry scripts write to the folder named by `WINDSCAPES_WORK` and keep downloads under `WINDSCAPES_RAW`.

1. `python3 geometry/gba_index.py` lists the GlobalBuildingAtlas files at the pinned revisions.
2. `bash geometry/run_cities.sh` extracts the buildings of every city in `geometry/cities.csv` and computes the morphology, terrain relief and data coverage of every candidate tile.
3. `python3 geometry/select_tiles.py` chooses four tiles per city by farthest-point sampling, and `python3 geometry/make_manifest.py` assigns the city splits and writes `manifest.csv`.
4. `bash geometry/export_geometry.sh GEOM` writes the heightmap of every tile and wind direction, and `python3 geometry/make_cases.py manifest.csv GEOM CASES` writes one solver case per simulation.
5. `bash simulation/run_node.sh CASES/cases.txt` runs the cases on every GPU of a node, with `LUW_BIN` set to the LatticeUrbanWind binary. A case is accepted only when `simulation/qa_case.py` passes.
6. `WINDSCAPES_CASES=CASES python3 benchmark/prep_bench.py $WINDSCAPES_DATA 16` writes `seq8/`, `stats/` and `geom/`.

The simulations use the LatticeUrbanWind solver with the CoolLBM engine. A 1 km tile with a 100 m nesting interface takes about 20 minutes on one NVIDIA H200 GPU.

## Wind-tunnel validation

`validation/build.py` sets up the AIJ benchmark cases A, B, C, D, E, F, K and M at full scale on the production grid, and `validation/extract.py` compares the finished runs with the measurements. Both scripts take the folder of the AIJ data as their first argument.

## License

The code is released under the MIT License. The dataset is released under CC BY-NC 4.0, and the buildings from the OpenStreetMap part of GlobalBuildingAtlas also carry the obligations of the ODbL.
