"""Training data for the benchmark.

Input is 4 consecutive 8 m frames plus fluid fraction, height and inflow roughness; target is the
next frame. Grids are zero padded to 128 x 128 x 32. Task 2 models also see the next frame on the
upstream columns.
"""
import csv
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

BENCH = os.environ.get("WINDSCAPES_DATA", "data")  # holds manifest.csv, splits/, seq8/, stats/, geom/
MANIFEST = f"{BENCH}/manifest.csv"

U_REF = 9.054423  # inflow speed at 100 m, the same for every case
S_REF = (0.1 * U_REF) ** 2  # stress scale
LOG_Z0 = {"urban": np.log(0.5), "suburban": np.log(0.1)}

NZ8P, NXY8P = 32, 128


def cases(split, part=None):
    out = []
    with open(MANIFEST) as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            if part is not None and test_group(r) != part:
                continue
            out.append(r)
    return out


def test_group(r):
    """A: orthogonal urban, B: oblique urban, C: orthogonal suburban (test split only)."""
    if r["inflow"] != "urban":
        return "C"
    return "A" if int(r["angle"]) % 90 == 0 else "B"


def pad8(a):
    """Pad (..., 25, 125, 125) to (..., 32, 128, 128)."""
    out = np.zeros(a.shape[:-3] + (NZ8P, NXY8P, NXY8P), a.dtype)
    out[..., :25, :125, :125] = a
    return out


FORCE = 2  # upstream 8 m columns given from the LES in task 2


def force_mask():
    m = np.zeros((1, NZ8P, NXY8P, NXY8P), np.float32)
    m[:, :25, :125, :FORCE] = 1
    return m


class SeqSet(Dataset):
    """Random windows of k input frames and `ahead` target frames.

    Returns x (3k+3, 32, 128, 128): k frames of velocity/U_REF, fluid fraction, height, log z0;
    with forced=True three more channels hold the next frame on the upstream FORCE columns.
    y (3*ahead, 32, 128, 128); w (1, 32, 128, 128) fluid fraction, zero on forced columns.
    """

    def __init__(self, rows, k=4, ahead=1, n_per_case=64, starts=None, seed=0, forced=False):
        self.rows, self.k, self.ahead, self.forced = rows, k, ahead, forced
        self.n_per_case = n_per_case
        self.starts = starts  # fixed start frames for evaluation, else random
        self.rng = np.random.default_rng(seed)
        self.static = {}

    def __len__(self):
        return len(self.rows) * (len(self.starts) if self.starts is not None else self.n_per_case)

    def _static(self, name, h, inflow):
        if name not in self.static:
            fl = h["fluid8"][:]
            s = np.zeros((3, 25, 125, 125), np.float32)
            s[0] = fl
            s[1] = ((np.arange(25, dtype=np.float32) + 0.5) * 8.0 / 200.0)[:, None, None]
            s[2] = LOG_Z0[inflow] - LOG_Z0["urban"]
            self.static[name] = s
        return self.static[name]

    def __getitem__(self, i):
        if self.starts is not None:
            r = self.rows[i // len(self.starts)]
            t0 = self.starts[i % len(self.starts)]
        else:
            r = self.rows[i // self.n_per_case]
            t0 = None
        with h5py.File(f"{BENCH}/seq8/{r['name']}.h5", "r") as h:
            n = h["u"].shape[0]
            if t0 is None:
                t0 = int(self.rng.integers(0, n - self.k - self.ahead + 1))
            u = h["u"][t0:t0 + self.k + self.ahead].astype(np.float32) / U_REF
            s = self._static(r["name"], h, r["inflow"])
        u = np.moveaxis(u, -1, 1).reshape(-1, 25, 125, 125)  # (frames*3, z, y, x)
        x = pad8(np.concatenate([u[:3 * self.k], s], 0))
        y = pad8(u[3 * self.k:])
        w = pad8(s[:1])
        if self.forced:
            m = force_mask()
            x = np.concatenate([x, y[:3] * m], 0)
            w = w * (1 - m)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w), r["name"]
