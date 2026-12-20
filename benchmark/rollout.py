"""Autoregressive rollouts for the three tasks, plus the LES records they are scored against.

usage:
  python3 rollout.py --task 1 --ckpt RUN/best.pt --out DIR     10 starts x 120 s from the LES
  python3 rollout.py --task 2 --ckpt RUN/best.pt --out DIR     597 s, upstream columns from the LES
  python3 rollout.py --task 3 --ckpt RUN/best.pt --out DIR     597 s free rollout
  python3 rollout.py --truth --out DIR                         the LES record used by tasks 2 and 3
  --baseline persistence|advection replaces --ckpt with a non-learned rule

Task 1 writes DIR/<case>.npz with, per start s, lead t (1..120) and ensemble member:
  mse_z, var_z   (S, T, 25)  squared error and truth variance summed over each 8 m layer
  mse_x, var_x   (S, T, 8)   the same over 16-cell bands of upstream distance
  ens_mse        (S, T)      squared error of the ensemble mean, summed over the domain
  crps           (S, T)      fluid-weighted CRPS per velocity component, in units of U_REF
  spec_p, spec_t (S, 4, 62)  horizontal spectra on the 28 m layer at leads 10, 30, 60, 120 s
  diverged       (S, E)      first lead with |u| > 5 U_REF, 0 if none
Squared errors and variances are summed over fluid cells and components; variances are about the
spatial mean of the truth at that time, so strata add up to the domain total.

Tasks 2 and 3 and --truth write DIR/<case>.npz with
  planes  (T, 3, 125, 125, 3) float16  velocity in m/s on the layers centred at 12, 28 and 60 m
  mean    (25, 125, 125, 3) float32    time mean
  m2      (25, 125, 125, 6) float32    uu, vv, ww, uv, uw, vw second moments about the mean
  diverged (1,) int32                  first step with |u| > 5 U_REF, 0 if none; velocities are clipped
                                       at 10 U_REF
  task 2 adds mse, var (T,) over unforced fluid cells, as in task 1
"""
import argparse
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

import data
import train

K = 4
HORIZON = 120
STARTS = [K + 47 * i for i in range(10)]  # first predicted frame index
PLANES = [1, 3, 7]
SPEC_LEADS = [10, 30, 60, 120]
XBANDS = 8  # 16-cell bands
DIVERGE = 5.0  # |u| / U_REF counted as divergence
CLIP = 10.0  # long records are clipped here so that moments stay finite


def load_seq(name):
    with h5py.File(f"{data.BENCH}/seq8/{name}.h5", "r") as h:
        u = h["u"][:].astype(np.float32) / data.U_REF  # (601, 25, 125, 125, 3)
        fl = h["fluid8"][:]
    return u, fl


def static_channels(fl, inflow):
    s = np.zeros((3, 25, 125, 125), np.float32)
    s[0] = fl
    s[1] = ((np.arange(25, dtype=np.float32) + 0.5) * 8.0 / 200.0)[:, None, None]
    s[2] = data.LOG_Z0[inflow] - data.LOG_Z0["urban"]
    return torch.from_numpy(data.pad8(s))


def to_ch(u):
    """(b, k, 25, 125, 125, 3) -> (b, 3k, 32, 128, 128) torch, zero padded."""
    u = torch.as_tensor(u)
    b, k = u.shape[:2]
    u = u.permute(0, 1, 5, 2, 3, 4).reshape(b, 3 * k, 25, 125, 125)
    return F.pad(u, (0, 3, 0, 3, 0, 7))


class Stepper:
    def __init__(self, ckpt=None, baseline=None, steps=8, tau=20.0):
        self.baseline, self.steps, self.tau = baseline, steps, tau
        self.gen = self.forced = False
        if ckpt:
            ck = torch.load(ckpt, map_location="cuda")
            meta = ck["meta"]
            self.forced = meta.get("forced", False)
            self.net = train.make_net(meta["model"], self.forced).cuda().eval()
            self.net.load_state_dict(ck["model"])
            self.gen = self.net.kind != "det"

    def start(self, hist):
        """Called once per rollout with the initial history."""
        if self.baseline == "advection":
            self.mean = hist.view(hist.shape[0], K, 3, *hist.shape[2:]).mean(1)
            d = self.mean * data.U_REF * 1.0 / 8.0  # cells per step
            D, H, W = hist.shape[2:]
            z, y, x = torch.meshgrid(*(torch.arange(n, device=hist.device, dtype=torch.float32) for n in (D, H, W)), indexing="ij")
            src = torch.stack([(x - d[:, 0]) / (W - 1), (y - d[:, 1]) / (H - 1), (z - d[:, 2]) / (D - 1)], -1)
            self.grid = src * 2 - 1

    @torch.no_grad()
    def __call__(self, hist, stat, mask, force=None):
        """hist (b, 3K, 32, 128, 128) on GPU; force (b, 3, ...) next frame on forced columns or None."""
        last = hist[:, -3:]
        if self.baseline == "persistence":
            return last
        if self.baseline == "advection":
            p = F.grid_sample(last - self.mean, self.grid, align_corners=True, padding_mode="border")
            return (self.mean + p * np.exp(-1.0 / self.tau)) * mask
        x = [hist, stat.expand(hist.shape[0], -1, -1, -1, -1)]
        if self.forced:
            x.append(force)
        x = torch.cat(x, 1)
        if self.gen:
            return train.sample(self.net, x, self.steps) * mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = self.net(x)
        return (last + d.float()) * mask


def spectrum(p):
    """Radially binned horizontal spectrum of (..., 3, 125, 125) planes, components summed."""
    f = torch.fft.rfft2(p - p.mean(dim=(-2, -1), keepdim=True))
    e = (f.abs() ** 2).sum(-3)  # (..., 125, 63)
    ky = torch.fft.fftfreq(125, device=p.device)[:, None]
    kx = torch.fft.rfftfreq(125, device=p.device)[None, :]
    idx = torch.bucketize((torch.sqrt(kx ** 2 + ky ** 2) * 125).flatten(), torch.arange(1, 63, device=p.device))
    out = torch.zeros(*e.shape[:-2], 64, device=p.device)
    out.index_add_(-1, idx, e.flatten(-2))
    return out[..., 1:63]


def errors(p, y, w):
    """Squared error and truth variance summed per layer and per upstream band. p, y (b, 3, 25, 125, 125)."""
    ym = (y * w).sum(dim=(2, 3, 4), keepdim=True) / w.sum()
    se = ((p - y) ** 2).sum(1) * w[:, 0]
    sv = ((y - ym) ** 2).sum(1) * w[:, 0]
    bands = lambda a: F.pad(a.sum(dim=(1, 2)), (0, 3)).view(a.shape[0], XBANDS, 16).sum(-1)
    return se.sum(dim=(2, 3)), sv.sum(dim=(2, 3)), bands(se), bands(sv)


def task1(stepper, rows, out, members, chunk):
    os.makedirs(out, exist_ok=True)
    S, E = len(STARTS), members
    for r in rows:
        path = f"{out}/{r['name']}.npz"
        if os.path.exists(path):
            continue
        torch.manual_seed(0)
        u, fl = load_seq(r["name"])
        stat = static_channels(fl, r["inflow"])[None].cuda()
        mask = torch.from_numpy(data.pad8((fl > 0).astype(np.float32)))[None, None].cuda()
        w = torch.from_numpy(fl)[None, None].cuda()
        hist = to_ch(np.stack([u[s - K:s] for s in STARTS])).cuda().repeat(E, 1, 1, 1, 1)  # member-major
        if stepper.baseline:
            stepper.start(hist)
            chunk = S * E
        rec = {k: np.zeros((S, HORIZON, n)) for k, n in [("mse_z", 25), ("var_z", 25), ("mse_x", XBANDS), ("var_x", XBANDS)]}
        ens_mse = np.zeros((S, HORIZON))
        crps = np.zeros((S, HORIZON))
        spec_p = np.zeros((S, len(SPEC_LEADS), 62))
        spec_t = np.zeros((S, len(SPEC_LEADS), 62))
        diverged = np.zeros((S, E), np.int32)
        for t in range(HORIZON):
            nxt = torch.cat([stepper(hist[i:i + chunk], stat, mask) for i in range(0, S * E, chunk)])
            hist = torch.cat([hist[:, 3:], nxt], 1)
            p = nxt[:, :, :25, :125, :125].view(E, S, 3, 25, 125, 125)
            y = to_ch(np.stack([u[s + t][None] for s in STARTS])).cuda()[:, :, :25, :125, :125]
            bad = (~(p.abs() <= DIVERGE)).flatten(2).any(-1).T.cpu().numpy() & (diverged == 0)
            diverged[bad] = t + 1
            for e in range(E):
                mz, vz, mx, vx = errors(p[e], y, w)
                for k, v in zip(("mse_z", "var_z", "mse_x", "var_x"), (mz, vz, mx, vx)):
                    rec[k][:, t] += v.cpu().numpy() / E
            pm = p.mean(0)
            ens_mse[:, t] = (((pm - y) ** 2).sum(1) * w[:, 0]).sum(dim=(1, 2, 3)).cpu().numpy()
            c = (p - y[None]).abs().mean(0)
            if E > 1:
                c = c - 0.5 * (p[:, None] - p[None]).abs().mean(dim=(0, 1))
            crps[:, t] = ((c * w).sum(dim=(2, 3, 4)) / (3 * w.sum())).sum(1).cpu().numpy()
            if t + 1 in SPEC_LEADS:
                j = SPEC_LEADS.index(t + 1)
                spec_p[:, j] = spectrum(p[:, :, :, PLANES[1]]).mean(0).cpu().numpy()
                spec_t[:, j] = spectrum(y[:, :, PLANES[1]]).cpu().numpy()
        np.savez(path, starts=np.array(STARTS), ens_mse=ens_mse.astype(np.float32), crps=crps.astype(np.float32),
                 spec_p=spec_p.astype(np.float32), spec_t=spec_t.astype(np.float32), diverged=diverged,
                 **{k: v.astype(np.float32) for k, v in rec.items()})


def summarize(frames_iter, n):
    """Accumulate planes and moments from an iterator of (25, 125, 125, 3) float32 frames in m/s."""
    planes = np.zeros((n, 3, 125, 125, 3), np.float16)
    s1 = np.zeros((25, 125, 125, 3))
    s2 = np.zeros((25, 125, 125, 6))
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for t, f in enumerate(frames_iter):
        planes[t] = f[PLANES]
        s1 += f
        for j, (a, b) in enumerate(pairs):
            s2[..., j] += f[..., a] * f[..., b]
    mean = s1 / n
    m2 = s2 / n - np.stack([mean[..., a] * mean[..., b] for a, b in pairs], -1)
    return planes, mean.astype(np.float32), m2.astype(np.float32)


def long(stepper, rows, out, task, truth=False):
    os.makedirs(out, exist_ok=True)
    fm = torch.from_numpy(data.force_mask())[None].cuda()
    for r in rows:
        path = f"{out}/{r['name']}.npz"
        if os.path.exists(path):
            continue
        torch.manual_seed(0)
        u, fl = load_seq(r["name"])
        n = u.shape[0] - K
        extra = {}
        if truth:
            it = (u[K + t] * data.U_REF for t in range(n))
        else:
            stat = static_channels(fl, r["inflow"])[None].cuda()
            mask = torch.from_numpy(data.pad8((fl > 0).astype(np.float32)))[None, None].cuda()
            w = torch.from_numpy(fl)[None, None].cuda() * (1 - fm[:, :, :25, :125, :125])
            hist = to_ch(u[None, :K]).cuda()
            stepper.start(hist)
            mse, var = np.zeros(n), np.zeros(n)
            div = np.zeros(1, np.int32)
            extra = dict(mse=mse, var=var, diverged=div)

            def gen(hist=hist):
                for t in range(n):
                    force = None
                    if task == 2:
                        y = to_ch(u[None, K + t][None]).cuda()
                        force = y * fm
                    nxt = stepper(hist, stat, mask, force)
                    if task == 2:
                        nxt = nxt * (1 - fm) + force
                        mz, vz, _, _ = errors(nxt[:, :, :25, :125, :125], y[:, :, :25, :125, :125], w)
                        mse[t], var[t] = mz.sum().item(), vz.sum().item()
                    hist = torch.cat([hist[:, 3:], nxt], 1)
                    f = nxt[0, :, :25, :125, :125].permute(1, 2, 3, 0).cpu().numpy()
                    if not div[0] and not (np.abs(f) <= DIVERGE).all():
                        div[0] = t + 1
                    yield np.clip(np.nan_to_num(f, nan=CLIP, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP) * data.U_REF
            it = gen()
        planes, mean, m2 = summarize(it, n)
        if task != 2:
            extra = {k: v for k, v in extra.items() if k == "diverged"}
        np.savez(path, planes=planes, mean=mean, m2=m2, fluid=fl, **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=[1, 2, 3])
    ap.add_argument("--ckpt")
    ap.add_argument("--baseline", choices=["persistence", "advection"])
    ap.add_argument("--tau", type=float, default=20.0, help="damping time of the advection baseline, s")
    ap.add_argument("--steps", type=int, default=4, help="flow-matching sampling steps")
    ap.add_argument("--members", type=int, default=0, help="task 1 ensemble size; default 4 for generative models")
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--truth", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", default=data.MANIFEST)
    ap.add_argument("--names", help="file with the case names to run, one per line")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th case starting at i")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data.MANIFEST = a.manifest
    i, n = map(int, a.shard.split("/"))
    rows = data.cases(a.split)
    if a.names:
        keep = set(open(a.names).read().split())
        rows = [r for r in rows if r["name"] in keep]
    rows = rows[i::n]
    if a.truth:
        long(None, rows, a.out, 3, truth=True)
        return
    stepper = Stepper(a.ckpt, a.baseline, a.steps, a.tau)
    if a.task == 1:
        task1(stepper, rows, a.out, a.members or (4 if stepper.gen else 1), a.chunk)
    else:
        long(stepper, rows, a.out, a.task)


if __name__ == "__main__":
    main()
