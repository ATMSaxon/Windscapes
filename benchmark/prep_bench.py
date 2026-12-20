"""Build benchmark tiers from production cases.

For each case writes
  $OUT/seq8/<case>.h5   u (601, 25, 125, 125, 3) float16, 8 m fluid-weighted mean of the 4 m frames
  $OUT/stats/<case>.h5  mean4/stress4 (50,250,250,{3,6}), mean8/stress8 (25,125,125,{3,6}) float16,
                        fluid4/fluid8 fluid fraction float32, block averages of the 2 m statistics
and once per geometry
  $OUT/geom/<geom>.npy  2 m heightmap of the full 2280 m domain

usage: [WINDSCAPES_CASES=case_root] python3 prep_bench.py OUT NWORKERS [case ...]
"""
import json
import os
import sys
import socket
from multiprocessing import Pool

import h5py
import numpy as np

PROD = os.environ.get("WINDSCAPES_CASES", "cases")


def block(a, w, f):
    """Weighted mean over f x f x f blocks of a (z, y, x, c) with weights w (z, y, x)."""
    z, y, x = w.shape
    c = a.shape[-1]
    aw = (a * w[..., None]).reshape(z // f, f, y // f, f, x // f, f, c).sum(axis=(1, 3, 5))
    ws = w.reshape(z // f, f, y // f, f, x // f, f).sum(axis=(1, 3, 5))
    out = np.where(ws[..., None] > 0, aw / np.maximum(ws, 1e-12)[..., None], 0.0)
    return out, ws / f**3


def do_case(args):
    out, name = args
    seq_path = f"{out}/seq8/{name}.h5"
    st_path = f"{out}/stats/{name}.h5"
    if os.path.exists(seq_path) and os.path.exists(st_path):
        return name, "skip"
    d = f"{PROD}/{name}"
    case = json.load(open(f"{d}/case.json"))
    geom = os.path.basename(os.path.dirname(os.path.realpath(f"{d}/heightmap.npy")))
    gpath = f"{out}/geom/{geom}.npy"
    if not os.path.exists(gpath):
        gtmp = f"{gpath}.{socket.gethostname()}.{os.getpid()}.tmp.npy"
        np.save(gtmp, np.load(f"{d}/heightmap.npy"))
        os.replace(gtmp, gpath)

    # statistics: 2 m -> 4 m and 8 m, weighted by fluid cells
    with h5py.File(f"{d}/RESULTS/dataset/20261212000000_stats.h5", "r") as h:
        fl2 = h["fluid"][:].astype(np.float64)
        mean2 = h["mean"][:].astype(np.float64)
        st2 = h["stress"][:].astype(np.float64)
    m4, fl4 = block(mean2, fl2, 2)
    s4, _ = block(st2, fl2, 2)
    m8, fl8 = block(mean2, fl2, 4)
    s8, _ = block(st2, fl2, 4)
    tmp = f"{st_path}.{socket.gethostname()}.{os.getpid()}.tmp"
    with h5py.File(tmp, "w") as h:
        for k, v in [("mean4", m4), ("stress4", s4), ("mean8", m8), ("stress8", s8)]:
            h.create_dataset(k, data=v.astype(np.float16))
        h.create_dataset("fluid4", data=fl4.astype(np.float32))
        h.create_dataset("fluid8", data=fl8.astype(np.float32))
        h.attrs["case"] = json.dumps(case)
        h.attrs["geom"] = geom
        h.attrs["stress_components"] = "uu,vv,ww,uv,uw,vw"
        h.attrs["layout"] = "z,y,x,component; z from 0 m, cell 4 m or 8 m, core x,y from 640 m"
    os.replace(tmp, st_path)

    # frames: 4 m -> 8 m, weighted by the 4 m fluid fraction
    with h5py.File(f"{d}/RESULTS/dataset/20261212000000_f2.h5", "r") as h:
        u = h["u"]
        ff = h["fluid_fraction"][:].astype(np.float32)
        n = u.shape[0]
        tmp = f"{seq_path}.{socket.gethostname()}.{os.getpid()}.tmp"
        with h5py.File(tmp, "w") as g:
            o = g.create_dataset("u", (n, 25, 125, 125, 3), np.float16, chunks=(1, 25, 125, 125, 3))
            for i in range(0, n, 20):
                a = u[i:i + 20].astype(np.float32)
                for j in range(a.shape[0]):
                    o[i + j] = block(a[j], ff, 2)[0].astype(np.float16)
            g.create_dataset("time_s", data=h["time_s"][:])
            g.create_dataset("fluid8", data=block(np.ones(ff.shape + (1,), np.float32), ff, 2)[1].astype(np.float32))
            g.attrs["spacing_m"] = 8.0
            g.attrs["geom"] = geom
            g.attrs["layout"] = "frame,z,y,x,component; z from 0 m, core x,y from 640 m"
        os.replace(tmp, seq_path)
    return name, "ok"


def main():
    out, nw = sys.argv[1], int(sys.argv[2])
    for s in ("seq8", "stats", "geom"):
        os.makedirs(f"{out}/{s}", exist_ok=True)
    names = sys.argv[3:] or sorted(n for n in os.listdir(PROD) if os.path.exists(f"{PROD}/{n}/done"))
    if os.environ.get("REVERSE"):
        names = names[::-1]
    with Pool(nw) as p:
        for name, r in p.imap_unordered(do_case, [(out, n) for n in names]):
            print(name, r, flush=True)


if __name__ == "__main__":
    main()
