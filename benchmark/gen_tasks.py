"""Write the task list of the full benchmark run (taskq.py format) to stdout.

Stages: hyperparameter sweeps scored on validation cases, selection, final training of every model
in a free and a forced version, evaluation of all models on all 576 test cases, task 3 metrics,
validation records of the final models for the model-selection study, and the seed floor.
"""
import itertools
import os

DATA = os.path.abspath(os.environ.get("WINDSCAPES_DATA", "data"))  # manifest.csv, splits/, seq8/, stats/
V = os.path.abspath(os.environ.get("WINDSCAPES_RUNS", "runs"))  # every training and evaluation output
SEED_CASES = os.path.abspath(os.environ.get("WINDSCAPES_SEED_CASES", "cases_seeds"))  # repeated-seed simulations
B = os.path.dirname(os.path.abspath(__file__))
D = f"{V}/queue/done"
TEST = f"{DATA}/splits/test.txt"
VAL24, VAL12, VAL8 = f"{DATA}/splits/val24.txt", f"{DATA}/splits/val12.txt", f"{DATA}/splits/val8.txt"
SEEDS = f"{DATA}/splits/seeds.txt"

ARCHS = ["unet", "fno", "ffno", "dilresnet", "transolver", "factformer"]
GEN = ["fm_unet", "pr_unet"]
LRS = {"3e-4": 3e-4, "1e-3": 1e-3}
SWEEP_H, FINAL_H = 1.0, 6.0
NT = 8  # shards per test evaluation
NT_GEN1 = 24  # shards of the generative task 1 evaluation (4 members)

lines = []


def task(tid, deps, cmd):
    lines.append(f"{tid} | {','.join(deps)} | cd {B} && {cmd}")


def done(*ids):
    return [f"{D}/{i}" for i in ids]


def nz(x):
    return {0: "0", 0.01: "01", 0.03: "03", 0.05: "05", 0.1: "10", 0.2: "20"}[x]


# ---------------------------------------------------------------- sweep grid
sweep = {}  # model -> list of (id, args)
for m in ARCHS:
    noises = [0, 0.01, 0.03, 0.05, 0.1, 0.2] if m == "unet" else [0, 0.03, 0.1, 0.2]
    sweep[m] = [(f"{m}_lr{l}_n{nz(n)}", f"--model {m} --lr {LRS[l]} --noise {n}") for l, n in itertools.product(LRS, noises)]
    if m == "unet":
        sweep[m] += [(f"unet_pf_lr{l}_n{nz(n)}", f"--model unet --pushforward --lr {LRS[l]} --noise {n}")
                     for l, n in itertools.product(LRS, [0, 0.03])]
for m in GEN:
    sweep[m] = [(f"{m}_lr{l}_n{nz(n)}", f"--model {m} --lr {LRS[l]} --noise {n}") for l, n in itertools.product(LRS, [0, 0.03])]
TAUS = [5, 10, 20, 40, 80, 160]
STEPS = [2, 4, 8]
ALL = ARCHS + GEN


def gen(m):
    return m[:3] in ("fm_", "pr_")


# ---------------------------------------------------------------- selection and final training (listed first: highest priority)
for m in ALL:
    ids = [i for i, _ in sweep[m]]
    task(f"sel_{m}", done(*[f"sv_{i}" for i in ids]),
         f"python3 pick.py select {V}/sel/{m}.json train {V}/val/t1 {' '.join(ids)}")
task("sel_adv", done(*[f"adv_tau{t}" for t in TAUS]),
     f"python3 pick.py select {V}/sel/adv.json tau {V}/val/t1 {' '.join(f'adv_tau{t}' for t in TAUS)}")
for m in ALL:
    for forced in (False, True):
        name = m + ("_forced" if forced else "")
        f = " --forced" if forced else ""
        task(f"fin_{name}", done(f"sel_{m}"),
             f"python3 train.py --model {m}{f} $(python3 pick.py args {V}/sel/{m}.json{f}) --batch 4 --hours {FINAL_H} "
             f"--workers 6 --eval_every 2000 --out {V}/runs/{name}")
task("sel_fmsteps", done(*[f"fmst{s}" for s in STEPS]),
     f"python3 pick.py select {V}/sel/fmsteps.json steps {V}/val/t1 {' '.join(f'fmst{s}' for s in STEPS)}")

# ---------------------------------------------------------------- sweep validation rollouts, then sweep training
for m in ALL:
    for i, _ in sweep[m]:
        names, extra = (VAL12, "--members 1 --steps 4") if gen(m) else (VAL24, "")
        task(f"sv_{i}", done(f"sw_{i}"),
             f"python3 rollout.py --task 1 --split val --names {names} {extra} --ckpt {V}/sweep/{i}/best.pt --out {V}/val/t1/{i}")
for m in ALL:
    for i, args in sweep[m]:
        task(f"sw_{i}", [], f"python3 train.py {args} --batch 4 --hours {SWEEP_H} --workers 6 --eval_every 1000 --out {V}/sweep/{i}")
for t in TAUS:
    task(f"adv_tau{t}", [], f"python3 rollout.py --task 1 --split val --names {VAL24} --baseline advection --tau {t} --out {V}/val/t1/adv_tau{t}")
for s in STEPS:
    task(f"fmst{s}", done("fin_fm_unet"),
         f"python3 rollout.py --task 1 --split val --names {VAL8} --members 4 --steps {s} --ckpt {V}/runs/fm_unet/best.pt --out {V}/val/t1/fmst{s}")

# ---------------------------------------------------------------- LES records
for i in range(NT):
    task(f"truth_{i}", [], f"python3 rollout.py --truth --shard {i}/{NT} --out {V}/eval/truth")
task("truth_val", [], f"python3 rollout.py --truth --split val --names {VAL24} --out {V}/eval/truth_val")

# ---------------------------------------------------------------- test evaluation
def ev_steps(m):
    return f"$(python3 pick.py args {V}/sel/fmsteps.json)" if m == "fm_unet" else ""


for m in GEN + ARCHS:  # generative first: their task 1 shards are the longest
    ck = f"{V}/runs/{m}/best.pt"
    deps1 = done(f"fin_{m}") + (done("sel_fmsteps") if m == "fm_unet" else [])
    n1 = NT_GEN1 if gen(m) else NT
    for i in range(n1):
        task(f"ev_{m}_t1_{i}", deps1, f"python3 rollout.py --task 1 --ckpt {ck} {ev_steps(m)} --names {TEST} --shard {i}/{n1} --out {V}/eval/t1/{m}")
    for i in range(NT):
        task(f"ev_{m}_t3_{i}", deps1, f"python3 rollout.py --task 3 --ckpt {ck} {ev_steps(m)} --names {TEST} --shard {i}/{NT} --out {V}/eval/t3/{m}")
    depf = done(f"fin_{m}_forced") + (done("sel_fmsteps") if m == "fm_unet" else [])
    for i in range(NT):
        task(f"ev_{m}_forced_t2_{i}", depf, f"python3 rollout.py --task 2 --ckpt {V}/runs/{m}_forced/best.pt {ev_steps(m)} --names {TEST} --shard {i}/{NT} --out {V}/eval/t2/{m}_forced")
adv = f"--baseline advection $(python3 pick.py args {V}/sel/adv.json)"
for t, sub in ((1, "t1"), (2, "t2"), (3, "t3")):
    for i in range(NT):
        task(f"ev_advection_{sub}_{i}", done("sel_adv"), f"python3 rollout.py --task {t} {adv} --names {TEST} --shard {i}/{NT} --out {V}/eval/{sub}/advection")

# ---------------------------------------------------------------- task 2 and 3 metrics
truths = done(*[f"truth_{i}" for i in range(NT)])
ds = f"python3 downstream.py --truth {V}/eval/truth --workers 16"
for m in ALL + ["advection"]:
    task(f"ds_t3_{m}", truths + done(*[f"ev_{m}_t3_{i}" for i in range(NT)]), f"{ds} --pred {V}/eval/t3/{m} --out {V}/eval/metrics/t3_{m}.csv")
for m in [a + "_forced" for a in ALL] + ["advection"]:
    task(f"ds_t2_{m}", truths + done(*[f"ev_{m}_t2_{i}" for i in range(NT)]), f"{ds} --pred {V}/eval/t2/{m} --out {V}/eval/metrics/t2_{m}.csv")
task("ctl", truths, f"python3 controls.py {V}/eval/truth {V}/eval/ctl")
task("ds_half", truths, f"{ds} --pred {V}/eval/truth --half --out {V}/eval/metrics/t3_half.csv")
for k in ("reversed", "shuffled"):
    task(f"ds_t3_{k}", done("ctl"), f"{ds} --pred {V}/eval/ctl/{k} --out {V}/eval/metrics/t3_{k}.csv")

# ---------------------------------------------------------------- validation records of the final models (model selection study)
for m in ALL + ["advection"]:
    if m == "advection":
        src, dep = adv, done("sel_adv")
    else:
        src, dep = f"--ckpt {V}/runs/{m}/best.pt {ev_steps(m)}", done(f"fin_{m}") + (done("sel_fmsteps") if m == "fm_unet" else [])
    task(f"vt1_{m}", dep, f"python3 rollout.py --task 1 --split val --names {VAL24} --members 1 {src} --out {V}/val/t1f/{m}")
    task(f"vt3_{m}", dep, f"python3 rollout.py --task 3 --split val --names {VAL24} {src} --out {V}/val/t3/{m}")
    task(f"vds_{m}", done(f"vt3_{m}", "truth_val"),
         f"python3 downstream.py --split val --truth {V}/eval/truth_val --workers 16 --pred {V}/val/t3/{m} --out {V}/val/metrics/t3_{m}.csv")

# ---------------------------------------------------------------- repeated seeds
task("prep_seeds", [f"{SEED_CASES}/{n}/done" for n in open(SEEDS).read().split()],
     f"WINDSCAPES_CASES={SEED_CASES} python3 prep_bench.py {DATA} 12 $(cat {SEEDS})")
task("truth_seeds", done("prep_seeds"), f"python3 rollout.py --truth --manifest {DATA}/manifest_seeds.csv --out {V}/eval/truth_seeds")
task("seedfloor", truths + done("truth_seeds"),
     f"python3 seedfloor.py {V}/eval/truth_seeds {V}/eval/truth {DATA}/manifest_seeds.csv {V}/eval/metrics/t3_seed.csv")

if __name__ == "__main__":
    print("# id | deps | command")
    print("\n".join(lines))
