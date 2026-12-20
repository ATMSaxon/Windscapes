"""Validation scores of task 1 records and the choice of a configuration from them.

usage:
  python3 pick.py select OUT.json KEY VAL_T1_ROOT ID ...   choose the ID with the lowest score
  python3 pick.py args SEL.json [--forced]                  print the training or rollout arguments
  python3 pick.py same SEL.json RUN [--forced]              exit 0 if RUN was trained with those arguments

The score is the case-mean VRMSE at leads 1, 5, 10, 30, 60 and 120 s, each clipped at CLIP, averaged
over the leads. KEY says how an ID maps to arguments: "train" reads ID's meta.json from the sweep
directory, "tau" and "steps" take the number at the end of the ID. With KEY "steps" the smallest
number of sampling steps within 1 % of the best score is chosen.
"""
import json
import os
import re
import sys

import numpy as np

V = os.environ.get("WINDSCAPES_RUNS", "runs")
LEADS = [1, 5, 10, 30, 60, 120]
CLIP = 10.0


def score(d, names):
    vals = []
    for n in names:
        r = np.load(f"{d}/{n}.npz")
        v = np.sqrt(r["mse_z"].sum(-1) / r["var_z"].sum(-1)).mean(0)
        v = np.nan_to_num(v, nan=CLIP, posinf=CLIP)
        vals.append(np.minimum(v[[l - 1 for l in LEADS]], CLIP).mean())
    return float(np.mean(vals))


def train_args(run):
    m = json.load(open(f"{run}/meta.json"))
    out = ["--lr", str(m["lr"]), "--noise", str(m["noise"])]
    if m.get("pushforward"):
        out.append("--pushforward")
    return out


def select(out, key, root, ids):
    dirs = {i: f"{root}/{i}" for i in ids if os.path.isdir(f"{root}/{i}")}
    names = None
    for d in dirs.values():
        have = {f[:-4] for f in os.listdir(d) if f.endswith(".npz")}
        names = have if names is None else names | have
    complete = {i: d for i, d in dirs.items() if names and all(os.path.exists(f"{d}/{n}.npz") for n in names)}
    scores = {i: score(d, sorted(names)) for i, d in complete.items()}
    if key == "steps":
        best = min(scores.values())
        num = lambda i: int(re.findall(r"\d+$", i)[0])
        pick = min((i for i, s in scores.items() if s <= 1.01 * best), key=num)
    else:
        pick = min(scores, key=scores.get)
    if key == "train":
        args = train_args(f"{V}/sweep/{pick}")
    else:
        args = [f"--{key}", re.findall(r"[\d.e-]+$", pick)[0]]
    rec = dict(pick=pick, args=args, scores=scores, cases=len(names), missing=sorted(set(ids) - set(complete)))
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps(rec, indent=1))


def main():
    if sys.argv[1] == "select":
        select(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif sys.argv[1] == "args":
        print(" ".join(chosen(sys.argv[2], "--forced" in sys.argv[3:])))
    elif sys.argv[1] == "same":
        run = sys.argv[3]
        ok = os.path.exists(f"{run}/done.json") and train_args(run) == chosen(sys.argv[2], "--forced" in sys.argv[4:])
        sys.exit(0 if ok else 1)


def chosen(sel, forced):
    args = json.load(open(sel))["args"]
    return [a for a in args if a != "--pushforward"] if forced else args


if __name__ == "__main__":
    main()
