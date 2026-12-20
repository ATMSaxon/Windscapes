"""Train one baseline under a fixed wall-clock budget.

usage: python3 train.py --model ARCH|fm_ARCH|pr_ARCH [--forced] [--noise 0.03] [--pushforward] --hours 6 --out DIR

ARCH is one of models.ARCHS. fm_ trains a conditional flow-matching sampler and pr_ a PDE-Refiner
(Lippe et al. 2023) around that network. Free models serve tasks 1 and 3; --forced trains the task 2
model, which also sees the next frame on the upstream columns and is not scored there.
--pushforward (Brandstetter et al. 2022) trains half of the batches on a second step whose input
holds the model's own first-step prediction, without gradient through the first step.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import data
import models


def wmse(pred, y, w):
    return ((pred - y) ** 2 * w).sum() / (w.sum() * y.shape[1])


RES_SCALE = 10.0  # flow matching works on (next - last) * RES_SCALE
LAST = slice(9, 12)  # channels of the last input frame


def fm_loss(net, x, y, w):
    """Conditional flow matching on the one-step residual, linear path from noise to data."""
    r = (y - x[:, LAST]) * RES_SCALE
    n = torch.randn_like(r)
    t = torch.rand(r.shape[0], 1, 1, 1, 1, device=r.device)
    xt = (1 - t) * n + t * r
    inp = torch.cat([x, xt, t.expand_as(r[:, :1])], 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = net(inp)
    return wmse(v.float(), r - n, w)


@torch.no_grad()
def fm_sample(net, x, steps=8):
    last = x[:, LAST]
    z = torch.randn_like(last)
    for i in range(steps):
        t = torch.full_like(z[:, :1], i / steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(torch.cat([x, z, t], 1))
        z = z + v.float() / steps
    return last + z / RES_SCALE


PR_STEPS = 3  # refinement steps
PR_SIGMA_MIN = 1e-2  # noise level of the last refinement step, in units of the scaled residual


def pr_sigma(k):
    return PR_SIGMA_MIN ** (k / PR_STEPS)


def pr_loss(net, x, y, w):
    """PDE-Refiner: step 0 predicts the residual, steps k >= 1 denoise it at noise level sigma_k."""
    r = (y - x[:, LAST]) * RES_SCALE
    b = r.shape[0]
    k = torch.randint(0, PR_STEPS + 1, (b,), device=r.device)
    sig = torch.tensor([pr_sigma(int(i)) for i in k], device=r.device).view(b, 1, 1, 1, 1)
    first = (k == 0).view(b, 1, 1, 1, 1).float()
    n = torch.randn_like(r)
    est = (1 - first) * (r + sig * n)
    kc = (k.float() / PR_STEPS).view(b, 1, 1, 1, 1).expand_as(r[:, :1])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(torch.cat([x, est, kc], 1))
    target = first * r + (1 - first) * n
    return wmse(out.float(), target, w)


@torch.no_grad()
def pr_sample(net, x):
    last = x[:, LAST]
    z = torch.zeros_like(last)
    for k in range(PR_STEPS + 1):
        kc = torch.full_like(z[:, :1], k / PR_STEPS)
        if k == 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(torch.cat([x, z, kc], 1)).float()
            continue
        s = pr_sigma(k)
        noisy = z + s * torch.randn_like(z)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            eps = net(torch.cat([x, noisy, kc], 1)).float()
        z = noisy - s * eps
    return last + z / RES_SCALE


def sample(net, x, steps=8):
    if net.kind == "fm":
        return fm_sample(net, x, steps)
    if net.kind == "pr":
        return pr_sample(net, x)
    return x[:, LAST] + net(x)


def forward(net, x):
    return sample(net, x)


def kind_of(name):
    return name[:2] if name[:3] in ("fm_", "pr_") else "det"


def make_net(name, forced):
    kind = kind_of(name)
    cin = (18 if forced else 15) + (4 if kind != "det" else 0)
    net = models.build(name if kind == "det" else name[3:], cin, 3)
    net.kind = kind
    return net


@torch.no_grad()
def evaluate(net, loader, dev):
    net.eval()
    num = torch.zeros(3, device=dev)
    den = torch.zeros_like(num)
    for x, y, w, _ in loader:
        x, y, w = x.to(dev), y.to(dev), w.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = forward(net, x)
        p = p.float()
        num += ((p - y) ** 2 * w).sum(dim=(0, 2, 3, 4))
        den += ((y - y.mean(dim=(2, 3, 4), keepdim=True)) ** 2 * w).sum(dim=(0, 2, 3, 4))
    net.train()
    rel = (num / den.clamp(min=1e-12)).sqrt().cpu().numpy()
    return float(rel.mean()), rel.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--forced", action="store_true")
    ap.add_argument("--noise", type=float, default=0.0, help="std of Gaussian noise added to the input frames, in U_REF")
    ap.add_argument("--pushforward", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--max_train", type=int, default=0, help="limit training cases (smoke tests)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    tr_rows, va_rows = data.cases("train"), data.cases("val")
    if a.max_train:
        ok = [r for r in tr_rows if os.path.exists(f"{data.BENCH}/seq8/{r['name']}.h5")]
        tr_rows, va_rows = ok[:a.max_train], ok[-2:]
    tr = data.SeqSet(tr_rows, seed=a.seed, forced=a.forced, ahead=2 if a.pushforward else 1)
    va = data.SeqSet(va_rows, starts=[50, 250, 450], forced=a.forced)

    def winit(i):
        ds = torch.utils.data.get_worker_info().dataset
        if hasattr(ds, "rng"):
            ds.rng = np.random.default_rng([a.seed, i, int(time.time())])

    tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, worker_init_fn=winit,
                    pin_memory=True, drop_last=True, persistent_workers=True)
    vl = DataLoader(va, 1, num_workers=a.workers)

    net = make_net(a.model, a.forced).to(dev)
    assert not (a.pushforward and (a.forced or net.kind != "det")), "pushforward is for free deterministic models"
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    budget = a.hours * 3600
    t0 = time.time()
    log = open(f"{a.out}/log.jsonl", "a")
    meta = dict(vars(a), params=models.n_params(net))
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print(meta, flush=True)

    step, best = 0, math.inf
    done = False
    while not done:
        for x, y, w, _ in tl:
            frac = (time.time() - t0) / budget
            if frac >= 1:
                done = True
                break
            lr = a.lr * (min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y, w = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), w.to(dev, non_blocking=True)
            if a.noise > 0:
                x[:, :12] += a.noise * torch.randn_like(x[:, :12]) * (w > 0)
            if a.pushforward and step % 2 == 1:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p1 = forward(net, x).float() * (x[:, 12:13] > 0)
                x = torch.cat([x[:, 3:12], p1, x[:, 12:15]], 1)
                y = y[:, 3:6]
            else:
                y = y[:, :3]
            if net.kind == "fm":
                loss = fm_loss(net, x, y, w)
            elif net.kind == "pr":
                loss = pr_loss(net, x, y, w)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = forward(net, x)
                loss = wmse(p.float(), y, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                rec = dict(step=step, t=round(time.time() - t0), loss=loss.item(), lr=lr)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if step % a.eval_every == 0:
                v, per = evaluate(net, vl, dev)
                rec = dict(step=step, t=round(time.time() - t0), val=v, val_per_channel=per)
                print(rec, flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if v < best:
                    best = v
                    torch.save({"model": net.state_dict(), "meta": meta, "step": step, "val": v}, f"{a.out}/best.pt")
    v, per = evaluate(net, vl, dev)
    if v < best:
        torch.save({"model": net.state_dict(), "meta": meta, "step": step, "val": v}, f"{a.out}/best.pt")
        best = v
    torch.save({"model": net.state_dict(), "meta": meta, "step": step, "val": v}, f"{a.out}/last.pt")
    json.dump(dict(steps=step, best_val=best, last_val=v, last_per_channel=per), open(f"{a.out}/done.json", "w"))
    print("finished", step, best, flush=True)


if __name__ == "__main__":
    main()
