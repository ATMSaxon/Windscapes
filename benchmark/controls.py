"""Control records built from the LES long records: time-reversed and frame-shuffled planes.
Both keep every frame's marginal distribution, the mean and the second moments, and change only
the temporal coherence.

usage: python3 controls.py TRUTH_DIR OUT_ROOT     (writes OUT_ROOT/reversed and OUT_ROOT/shuffled)
"""
import os
import sys

import numpy as np

src, root = sys.argv[1], sys.argv[2]
for kind in ("reversed", "shuffled"):
    os.makedirs(f"{root}/{kind}", exist_ok=True)
rng = np.random.default_rng(20261216)
for f in sorted(os.listdir(src)):
    d = dict(np.load(f"{src}/{f}"))
    p = d["planes"]
    np.savez(f"{root}/reversed/{f}", **dict(d, planes=p[::-1]))
    np.savez(f"{root}/shuffled/{f}", **dict(d, planes=p[rng.permutation(len(p))]))
