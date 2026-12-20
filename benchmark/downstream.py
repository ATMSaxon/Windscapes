"""Task 2 and task 3 metrics from long-rollout records (rollout.py --task 2 or 3) against the LES records.

usage: python3 downstream.py --pred DIR --truth DIR --out metrics.csv [--half]

--half scores the first half of --pred against the second half of --truth; with the LES records on
both sides this gives the half-window sampling-error estimate.

Metrics per case (all on fluid cells, the 0 to 8 m layer excluded):
  diverged                  1 if the rollout passed 5 U_REF (its velocities are clipped at 10 U_REF)
  rel_mean, rel_tke         relative L2 errors of the time mean and TKE
  inc_<z>_<dir>             relative L2 error of the map of directional space-time increments
                            D(x) = E|u(x + 16 m e, t + 2 s) - u(x, t)|^2, e downstream, upstream or
                            cross-stream (both signs averaged)
  asym_<z>                  error of the asymmetry (D_up - D_down) / (D_up + D_down), domain mean
  obs_<z>_<dir>             Wasserstein-1 distance of the 2 s speed increments seen by an observer
                            moving 8 m/s (one cell per frame) along a 192 m line, in m/s
  spec_err_<z>              mean |log10 ratio| of time-averaged horizontal spectra on plane z
  corr_err_<z>              RMS error of two-point time-lag correlation curves of u'
  gust_err_<z>              relative L2 error of the per-cell maximum 3 s mean speed
Directional scores are also averaged over directions as inc_<z> and obs_<z>.
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

import data

PLANE_Z = [12, 28, 60]
OBS_PLANES = {28: 1, 60: 2}
SEPS = [2, 4, 8]  # cells (16, 32, 64 m)
LAGS = np.arange(0, 31)
PATH = 24  # cells, 192 m
INC = 2  # s
SHIFT, LAG = 2, 2  # 16 m, 2 s


def load(path, window):
    d = np.load(path)
    planes = d["planes"].astype(np.float32)
    n = planes.shape[0]
    if window == "first":
        planes = planes[: n // 2]
    elif window == "second":
        planes = planes[n // 2:]
    return d, planes


def rel(a, b, w):
    num = (((a - b) ** 2).sum(-1) * w).sum()
    den = ((b ** 2).sum(-1) * w).sum()
    return float(np.sqrt(num / max(den, 1e-12)))


def spectrum(p):
    """Radially binned horizontal spectrum of a (T, 125, 125, 3) plane, time averaged."""
    f = np.fft.rfft2(p - p.mean(axis=(1, 2), keepdims=True), axes=(1, 2))
    e = (np.abs(f) ** 2).sum(-1).mean(0)  # (125, 63)
    ky = np.fft.fftfreq(125)[:, None]
    kx = np.fft.rfftfreq(125)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2) * 125
    bins = np.arange(1, 63)
    idx = np.digitize(k.ravel(), bins)
    return np.bincount(idx, e.ravel(), minlength=64)[1:63]


def observer_increments(p, fl, direction):
    """Speed increments over INC s seen by observers moving one cell per frame."""
    speed = np.linalg.norm(p, axis=-1)  # (T, y, x)
    if direction == "up":
        speed, fl = speed[:, :, ::-1], fl[:, ::-1]
    elif direction == "cross":
        speed, fl = speed.transpose(0, 2, 1), fl.T
    T, ny, nx = speed.shape
    out = []
    for y0 in range(0, ny, 4):
        for x0 in range(0, nx - PATH, PATH):
            if fl[y0, x0:x0 + PATH].min() < 0.9:
                continue
            for t0 in range(0, T - PATH, 8):
                s = speed[t0 + np.arange(PATH), y0, x0 + np.arange(PATH)]
                out.append(s[INC:] - s[:-INC])
    return np.concatenate(out) if out else np.zeros(0)


def w1(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    q = (np.arange(2000) + 0.5) / 2000
    return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean())


def increments(p, fl, direction):
    """Map of E|u(x + SHIFT e, t + LAG) - u(x, t)|^2 over the plane, NaN where either cell is not fluid."""
    if direction == "up":
        p, fl = p[:, :, ::-1], fl[:, ::-1]
    elif direction in ("cross+", "cross-"):
        p, fl = p.transpose(0, 2, 1, 3), fl.T
        if direction == "cross-":
            p, fl = p[:, :, ::-1], fl[:, ::-1]
    a, b = p[:-LAG, :, :-SHIFT], p[LAG:, :, SHIFT:]
    d = ((b - a) ** 2).sum(-1).mean(0)
    ok = (fl[:, :-SHIFT] > 0.9) & (fl[:, SHIFT:] > 0.9)
    return np.where(ok, d, np.nan)


def inc_maps(p, fl):
    m = {d: increments(p, fl, d) for d in ("down", "up", "cross+", "cross-")}
    m["cross"] = 0.5 * (m.pop("cross+") + m.pop("cross-")[:, ::-1])  # both indexed by the cell pair
    return m


def lag_corr(p, fl):
    u = p[..., 0] - p[..., 0].mean(0, keepdims=True)  # (T, y, x)
    sd = u.std(0) + 1e-6
    T = u.shape[0]
    c = np.zeros((len(SEPS), len(LAGS)))
    for i, r in enumerate(SEPS):
        m = (fl[:, :-r] > 0.9) & (fl[:, r:] > 0.9)
        for j, tau in enumerate(LAGS):
            a = u[: T - tau, :, :-r]
            b = u[tau:, :, r:]
            cc = (a * b).mean(0) / (sd[:, :-r] * sd[:, r:])
            c[i, j] = cc[m].mean()
    return c


def gust(p):
    s = np.linalg.norm(p, axis=-1)
    cs = np.cumsum(np.concatenate([np.zeros_like(s[:1]), s], 0), 0)
    return ((cs[3:] - cs[:-3]) / 3.0).max(0)


def case_metrics(pred, truth):
    dp, pp = load(pred, "all")
    dt, pt = load(truth, "all")
    fl = dt["fluid"]
    w = fl.copy()
    w[0] = 0
    div = dp["diverged"][0] > 0 if "diverged" in dp else not (np.abs(pp) <= 5 * data.U_REF).all()
    out = {"diverged": float(div), "rel_mean": rel(dp["mean"], dt["mean"], w)}
    kp = 0.5 * dp["m2"][..., :3].sum(-1, keepdims=True)
    kt = 0.5 * dt["m2"][..., :3].sum(-1, keepdims=True)
    out["rel_tke"] = rel(kp, kt, w)
    out.update(plane_metrics(pp, pt, fl))
    return out


def plane_metrics(pp, pt, fl):
    out = {}
    for k, z in enumerate(PLANE_Z):
        lz = data_layer(z)
        out[f"spec_err_{z}"] = float(np.abs(np.log10((spectrum(pp[:, k]) + 1e-12) / (spectrum(pt[:, k]) + 1e-12))).mean())
        if z in OBS_PLANES:
            mp, mt = inc_maps(pp[:, k], fl[lz]), inc_maps(pt[:, k], fl[lz])
            for d in ("down", "up", "cross"):
                ok = np.isfinite(mt[d])
                out[f"inc_{z}_{d}"] = float(np.sqrt(((mp[d] - mt[d])[ok] ** 2).sum() / (mt[d][ok] ** 2).sum()))
                out[f"obs_{z}_{d}"] = w1(observer_increments(pp[:, k], fl[lz], d),
                                         observer_increments(pt[:, k], fl[lz], d))
            asym = lambda m: (np.nanmean(m["up"]) - np.nanmean(m["down"])) / (np.nanmean(m["up"]) + np.nanmean(m["down"]))
            out[f"asym_{z}"] = float(abs(asym(mp) - asym(mt)))
            out[f"inc_{z}"] = float(np.mean([out[f"inc_{z}_{d}"] for d in ("down", "up", "cross")]))
            out[f"obs_{z}"] = float(np.mean([out[f"obs_{z}_{d}"] for d in ("down", "up", "cross")]))
            out[f"corr_err_{z}"] = float(np.sqrt(((lag_corr(pp[:, k], fl[lz]) - lag_corr(pt[:, k], fl[lz])) ** 2).mean()))
        if z in (12, 28):
            gw = (fl[lz] > 0.9).astype(np.float32)
            out[f"gust_err_{z}"] = rel(gust(pp[:, k])[..., None], gust(pt[:, k])[..., None], gw)
    return out


def data_layer(z):
    return int(z // 8)


def one(args):
    name, pp, pt, half = args
    return name, (half_metrics(pp, pt) if half else case_metrics(pp, pt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = {r["name"]: r for r in data.cases(a.split)}
    jobs = [(n, f"{a.pred}/{n}.npz", f"{a.truth}/{n}.npz", a.half) for n in sorted(rows)]
    jobs = [j for j in jobs if os.path.exists(j[1]) and os.path.exists(j[2])]
    with Pool(a.workers) as pool:
        res = dict(pool.imap_unordered(one, jobs))
    with open(a.out, "w", newline="") as f:
        wr = None
        for name in sorted(res):
            r = rows[name]
            rec = dict(name=name, city=r["city"], group=data.test_group(r), **res[name])
            if wr is None:
                wr = csv.DictWriter(f, fieldnames=list(rec))
                wr.writeheader()
            wr.writerow(rec)


def half_metrics(pred, truth):
    """Metrics of the first half of `pred` against the second half of `truth` (sampling-error estimate)."""
    _, pp = load(pred, "first")
    dt, pt = load(truth, "second")
    return plane_metrics(pp, pt, dt["fluid"])


if __name__ == "__main__":
    main()
