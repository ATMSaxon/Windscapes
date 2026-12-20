"""Benchmark tables from the rollout records, the per-case metric files and the sweep records.

usage: python3 summarize.py RUNS_DIR > tables.md      (RUNS_DIR holds eval/, val/, runs/, sweep/, sel/)

Test numbers are means over all test cases; the bracket is a 95% bootstrap interval over test cities.
"""
import csv
import json
import os
import sys

import numpy as np

import data

LEADS1 = [1, 5, 10, 30, 60, 120]
LEADS2 = [1, 5, 10, 30, 60, 120, 300, 597]
ZBANDS = [(0, 2), (2, 6), (6, 12), (12, 25)]  # 8 m layers: 0-16, 16-48, 48-96, 96-200 m
T3COLS = ["diverged", "rel_mean", "rel_tke", "inc_28", "inc_60", "asym_28", "asym_60", "obs_28", "obs_60",
          "spec_err_28", "spec_err_60", "corr_err_28", "corr_err_60", "gust_err_12"]
INC = ["inc_28", "inc_60", "obs_28", "obs_60"]
ORDER = ["persistence", "advection", "unet", "fno", "ffno", "dilresnet", "transolver", "factformer", "fm_unet", "pr_unet",
         "half", "seed", "reversed", "shuffled"]
RNG = np.random.default_rng(0)


def order(names):
    base = lambda n: n.replace("_forced", "")
    return sorted(names, key=lambda n: (ORDER.index(base(n)) if base(n) in ORDER else 99, n))


def boot(vals, cities, n=2000):
    vals, cities = np.asarray(vals, float), np.asarray(cities)
    u = np.unique(cities)
    per = {c: vals[cities == c] for c in u}
    means = [np.concatenate([per[c] for c in RNG.choice(u, len(u))]).mean() for _ in range(n)]
    return vals.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def fmt(m, lo, hi, d=3):
    if max(abs(m), abs(hi)) >= 1000:
        return f"{m:.2e} [{lo:.2e}, {hi:.2e}]"
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def num(x, d=3):
    return f"{x:.2e}" if abs(x) >= 1000 else f"{x:.{d}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def vrmse_t1(d):
    return np.sqrt(d["mse_z"].sum(-1) / d["var_z"].sum(-1)).mean(0)  # (T,)


def load(path, keys=None):
    with np.load(path) as d:
        return {k: d[k] for k in (keys or d.files)}


def t1_records(root, m, names):
    return [(n, load(f"{root}/{m}/{n}.npz")) for n in names if os.path.exists(f"{root}/{m}/{n}.npz")]


def models_table(V):
    rows = []
    for m in order(os.listdir(f"{V}/runs")):
        run = f"{V}/runs/{m}"
        if not os.path.exists(f"{run}/done.json"):
            continue
        meta, done = json.load(open(f"{run}/meta.json")), json.load(open(f"{run}/done.json"))
        rows.append([m, f"{meta['params'] / 1e6:.1f}", f"{meta['lr']:g}", f"{meta['noise']:g}",
                     "yes" if meta.get("pushforward") else "no", str(done["steps"]), f"{meta['hours']:g}", f"{done['best_val']:.4f}"])
    return table(["model", "params (M)", "lr", "input noise", "pushforward", "steps", "GPU hours", "val one-step error"], rows)


def task1(V, names, meta):
    root = f"{V}/eval/t1"
    rows, strat, groups = [], [], []
    for m in order(os.listdir(root)):
        recs = t1_records(root, m, names)
        if not recs:
            continue
        cities = [meta[n]["city"] for n, _ in recs]
        v = np.array([vrmse_t1(d) for _, d in recs])
        ve = np.array([np.sqrt(d["ens_mse"] / d["var_z"].sum(-1)).mean(0) for _, d in recs])
        crps = np.array([d["crps"].mean(0) for _, d in recs])
        spec = np.array([np.abs(np.log10((d["spec_p"] + 1e-12) / (d["spec_t"] + 1e-12))).mean(-1).mean(0) for _, d in recs])
        div = np.mean([(d["diverged"] > 0).mean() for _, d in recs])
        r = [m, str(len(recs))] + [fmt(*boot(v[:, l - 1], cities)) for l in LEADS1]
        r += [fmt(*boot(ve[:, 9], cities)), f"{crps[:, 9].mean():.4f}", num(spec[:, 1].mean()), num(spec[:, 3].mean()), f"{div:.3f}"]
        rows.append(r)
        zb = [np.mean([np.sqrt(d["mse_z"][:, 9, a:b].sum(-1) / d["var_z"][:, 9, a:b].sum(-1)).mean() for _, d in recs]) for a, b in ZBANDS]
        xb = [np.mean([np.sqrt(d["mse_x"][:, 9, k] / d["var_x"][:, 9, k]).mean() for _, d in recs]) for k in range(8)]
        strat.append([m] + [num(x) for x in zb] + [num(x) for x in xb])
        g = np.array([data.test_group(meta[n]) for n, _ in recs])
        groups.append([m] + [num(v[g == k, 9].mean()) for k in "ABC"] + [num(v[g == k, 59].mean()) for k in "ABC"])
    h = ["model", "cases"] + [f"VRMSE {l} s" for l in LEADS1] + ["ens. VRMSE 10 s", "CRPS 10 s", "spec. err 30 s", "spec. err 120 s", "diverged"]
    hs = ["model"] + [f"z {a * 8}-{b * 8} m" for a, b in ZBANDS] + [f"x {16 * k * 8}-{min(125, 16 * k + 16) * 8} m" for k in range(8)]
    hg = ["model"] + [f"10 s, group {k}" for k in "ABC"] + [f"60 s, group {k}" for k in "ABC"]
    return (table(h, rows) + "\n\nVRMSE at 10 s by height and by distance from the inflow face\n\n" + table(hs, strat)
            + "\n\nVRMSE by test group (A orthogonal urban, B oblique urban, C orthogonal suburban)\n\n" + table(hg, groups))


def task2(V, names, meta):
    root = f"{V}/eval/t2"
    rows = []
    for m in order(os.listdir(root)):
        recs = [(n, load(f"{root}/{m}/{n}.npz", ["mse", "var"])) for n in names if os.path.exists(f"{root}/{m}/{n}.npz")]
        if not recs:
            continue
        cities = [meta[n]["city"] for n, _ in recs]
        v = np.array([np.sqrt(d["mse"] / d["var"]) for _, d in recs])
        rows.append([m, str(len(recs))] + [fmt(*boot(v[:, l - 1], cities)) for l in LEADS2])
    return table(["model", "cases"] + [f"VRMSE {l} s" for l in LEADS2], rows)


def csv_models(mdir, prefix):
    return order(f[len(prefix):-4] for f in os.listdir(mdir) if f.startswith(prefix) and f.endswith(".csv"))


def metric_table(mdir, prefix, names):
    rows = []
    for m in csv_models(mdir, prefix):
        recs = [r for r in read_csv(f"{mdir}/{prefix}{m}.csv") if r["name"] in names]
        if not recs:
            continue
        cities = [r["city"] for r in recs]
        row = [m, str(len(recs))]
        for c in T3COLS:
            row.append(fmt(*boot([float(r[c]) for r in recs], cities)) if recs[0].get(c, "") != "" else "")
        rows.append(row)
    return table(["model", "cases"] + T3COLS, rows)


def group_t3(mdir, prefix, meta):
    rows = []
    for m in csv_models(mdir, prefix):
        recs = [r for r in read_csv(f"{mdir}/{prefix}{m}.csv") if r["name"] in meta]
        if not recs or m == "seed":
            continue
        g = np.array([r["group"] for r in recs])
        x = np.array([float(r["inc_28"]) for r in recs])
        o = np.array([float(r["obs_28"]) for r in recs])
        rows.append([m] + [num(x[g == k].mean()) for k in "ABC"] + [num(o[g == k].mean()) for k in "ABC"])
    return table(["model"] + [f"inc_28, group {k}" for k in "ABC"] + [f"obs_28, group {k}" for k in "ABC"], rows)


def sweep_table(V):
    out = []
    for f in sorted(os.listdir(f"{V}/sel")):
        sel = json.load(open(f"{V}/sel/{f}"))
        rows = []
        for i, s in sorted(sel["scores"].items(), key=lambda kv: kv[1]):
            run = f"{V}/sweep/{i}"
            extra = [""] * 5
            if os.path.exists(f"{run}/done.json"):
                d, mt = json.load(open(f"{run}/done.json")), json.load(open(f"{run}/meta.json"))
                extra = [f"{mt['lr']:g}", f"{mt['noise']:g}", "yes" if mt.get("pushforward") else "no", str(d["steps"]), f"{d['best_val']:.4f}"]
            rows.append([i + (" (chosen)" if i == sel["pick"] else "")] + extra + [f"{s:.3f}"])
        rows += [[i, "", "", "", "", "", "no record"] for i in sel["missing"]]
        out.append(f"{f[:-5]} ({sel['cases']} validation cases)\n\n"
                   + table(["configuration", "lr", "noise", "pushforward", "steps", "val one-step error", "val rollout score"], rows))
    return "\n\n".join(out)


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def s1_of(recs):
    return np.array([vrmse_t1(d)[:10].mean() for _, d in recs])


def stat_score(rows):
    return {r["name"]: np.mean([float(r[c]) for c in INC]) for r in rows}


def selection(V, test_names, meta):
    """Choosing a model for long-term statistics by its short-term skill S1 (mean VRMSE over 1-10 s).
    First on the validation cases, scored on test; then leave one test city out."""
    have = lambda m: all(os.path.exists(p) for p in (f"{V}/val/metrics/t3_{m}.csv", f"{V}/eval/metrics/t3_{m}.csv"))
    learned = [m for m in order(os.listdir(f"{V}/val/t1f")) if have(m)] if os.path.isdir(f"{V}/val/t1f") else []
    if len(learned) < 3:
        return "fewer than three models with validation records"
    vnames = open(f"{data.BENCH}/splits/val24.txt").read().split()
    rows, A = [], []
    for m in learned:
        s1v = s1_of(t1_records(f"{V}/val/t1f", m, vnames)).mean()
        stv = np.mean(list(stat_score(read_csv(f"{V}/val/metrics/t3_{m}.csv")).values()))
        s1t = s1_of(t1_records(f"{V}/eval/t1", m, test_names)).mean()
        tr = read_csv(f"{V}/eval/metrics/t3_{m}.csv")
        inct = [np.mean([float(r[c]) for r in tr]) for c in INC]
        A.append([s1v, stv, s1t, np.mean(inct)] + inct)
        rows.append([m, num(s1v), num(stv), num(s1t), num(np.mean(inct))] + [num(x) for x in inct])
    A = np.array(A)
    rows.append(["Spearman with S1 test", "", "", "1.00"] + [f"{spearman(A[:, 2], A[:, j]):.2f}" for j in range(3, A.shape[1])])
    h = ["model", "S1 val", "stat. score val", "S1 test", "stat. score test"] + [f"{c} test" for c in INC]
    a, b, best = int(np.argmin(A[:, 0])), int(np.argmin(A[:, 1])), int(np.argmin(A[:, 3]))
    note = (f"The statistics score is the mean of {', '.join(INC)}. On validation, S1 selects {learned[a]} "
            f"(test statistics score {num(A[a, 3])}) and the statistics score selects {learned[b]} ({num(A[b, 3])}); "
            f"the lowest test statistics score is {learned[best]}'s ({num(A[best, 3])}).")
    out = [table(h, rows) + "\n\n" + note]

    per = {}
    for m in learned:
        recs = t1_records(f"{V}/eval/t1", m, test_names)
        per[m] = (dict(zip([n for n, _ in recs], s1_of(recs))), stat_score(read_csv(f"{V}/eval/metrics/t3_{m}.csv")))
    common = sorted(set.intersection(*[set(per[m][0]) & set(per[m][1]) for m in learned]))
    rows, reg_a, reg_b = [], [], []
    for c in sorted({meta[n]["city"] for n in common}):
        tr = [n for n in common if meta[n]["city"] != c]
        te = [n for n in common if meta[n]["city"] == c]
        mean = lambda k, m, ns: np.mean([per[m][k][n] for n in ns])
        st_te = np.array([mean(1, m, te) for m in learned])
        a = int(np.argmin([mean(0, m, tr) for m in learned]))
        b = int(np.argmin([mean(1, m, tr) for m in learned]))
        reg_a.append(st_te[a] - st_te.min())
        reg_b.append(st_te[b] - st_te.min())
        rows.append([c, learned[a], num(st_te[a]), learned[b], num(st_te[b]), learned[int(np.argmin(st_te))], num(st_te.min())])
    rows.append(["mean regret", "", num(np.mean(reg_a)), "", num(np.mean(reg_b)), "", "0"])
    out.append("Leave one test city out: the model is chosen on the other test cities and scored on the held-out city "
               "with the statistics score.\n\n"
               + table(["held-out city", "chosen by S1", "score", "chosen by statistics", "score", "best", "score"], rows))
    return "\n\n".join(out)


def main():
    V = sys.argv[1]
    meta = {r["name"]: r for r in data.cases("test")}
    names = sorted(meta)
    md = f"{V}/eval/metrics"
    out = ["# Benchmark results", ""]
    out += ["## Models", "", models_table(V), ""]
    out += ["## Task 1, open-domain forecasting", "", task1(V, names, meta), ""]
    out += ["## Task 2, boundary-driven simulation", "", task2(V, names, meta), "", "Task 2 statistics", "",
            metric_table(md, "t2_", set(names)), ""]
    out += ["## Task 3, turbulence generation", "",
            "half: first against second half of the LES record. seed: the case rerun with a new inflow seed, scored against "
            "the original record. reversed and shuffled: the LES record played backwards or in random frame order.", "",
            metric_table(md, "t3_", set(names)), "", "By test group", "", group_t3(md, "t3_", meta), ""]
    out += ["## Model selection", "", selection(V, names, meta), ""]
    out += ["## Hyperparameter sweeps on validation cases", "", sweep_table(V), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
