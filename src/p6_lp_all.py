"""Fine trust-region LP positivity push (maxmin_lp.lp_push, small radius) on every saved exact
solution of several maxmin.py result files, in parallel. The default radius 0.05 stalled on
U(6,6,9,12) solution 30; radius 0.01 made it positive (ML6n311).
usage: p6_lp_all.py out.json results1.json results2.json ... [--r 0.01] [--workers 12]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json
from multiprocessing import Pool
import numpy as np


def task(args):
    path, idx, r, steps = args
    from maxmin import setup, _G, margins
    from maxmin_lp import lp_push
    data = json.load(open(path))
    setup(data["spec"])
    prob = _G["prob"]
    z = np.array(data["results"][idx]["z"])
    m0 = float(margins(prob, z)[0].min())
    best = (m0, z)
    for rr in (r, r / 5):
        z2, m1 = lp_push(prob, best[1], steps=steps, r=rr)
        if m1 > best[0]:
            best = (float(m1), z2)
        if best[0] > 0:
            break
    ok, why = prob.valid(best[1])
    return {"file": path, "pm": data["spec"]["pm"], "index": idx, "margin_before": m0, "margin_after": best[0],
            "valid_basic": bool(ok), "why": why, "z": list(map(float, best[1]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("files", nargs="+")
    ap.add_argument("--r", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = [(f, i, a.r, a.steps) for f in a.files for i in range(len(json.load(open(f))["results"]))]
    res = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(task, jobs):
            res.append(r)
            print(f"{r['pm']} #{r['index']}: {r['margin_before']:.4g} -> {r['margin_after']:.4g} "
                  f"valid={r['valid_basic']} {r['why']}", flush=True)
            json.dump(res, open(a.out, "w"))
    print("positive:", sum(r["margin_after"] > 0 for r in res), "of", len(res))


if __name__ == "__main__":
    main()
