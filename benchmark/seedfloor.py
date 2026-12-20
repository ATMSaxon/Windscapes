"""Seed-to-seed floor of the task 3 metrics: each repeated-seed LES record scored against the LES
record of the same test case with its original inflow seed.

usage: python3 seedfloor.py SEED_TRUTH_DIR TRUTH_DIR SEED_MANIFEST OUT.csv
"""
import csv
import sys
from multiprocessing import Pool

import data
import downstream


def one(args):
    seed_name, base_name = args
    return seed_name, base_name, downstream.case_metrics(f"{sys.argv[1]}/{seed_name}.npz", f"{sys.argv[2]}/{base_name}.npz")


def main():
    test = {r["name"]: r for r in data.cases("test")}
    base_of = {}
    with open(sys.argv[3]) as f:
        for r in csv.DictReader(f):
            prefix = r["name"].rsplit("_s", 1)[0]
            base = [n for n in test if n.rsplit("_s", 1)[0] == prefix]
            base_of[r["name"]] = base[0]
    with Pool(12) as pool:
        res = pool.map(one, sorted(base_of.items()))
    with open(sys.argv[4], "w", newline="") as f:
        wr = None
        for seed_name, base_name, m in res:
            r = test[base_name]
            rec = dict(name=base_name, city=r["city"], group=data.test_group(r), seed_case=seed_name, **m)
            if wr is None:
                wr = csv.DictWriter(f, fieldnames=list(rec))
                wr.writeheader()
            wr.writerow(rec)


if __name__ == "__main__":
    main()
