"""Simulated-annealing walks on the solution family of an exact (not yet positive) solution,
maximising the minimum feasibility margin (global alternative to the LP push, which stalls at
negative local maxima). Several walkers per start, all starts in one pool.
usage: p6_anneal_margin.py out.json lp_fine_all.json --pick "6,6,9,12:0" "6,6,10,11:3" ...
       p6_anneal_margin.py out.json - --maxmin p6_maxmin_X.json ... --top 6   (run from results/)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json
from multiprocessing import Pool
import numpy as np


def walk(args):
    path, idx, z0, seed, steps, T0, sig0 = args
    from maxmin import setup, _G, margins, correct
    from maxmin_lp import lp_push
    data = json.load(open(path))
    setup(data["spec"])
    prob = _G["prob"]
    rng = np.random.default_rng(seed)
    f = lambda z: -float(margins(prob, z)[0].min())
    z = np.array(z0); fz = f(z); best = (fz, z.copy()); sig = sig0
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-5
        try:
            _, J = prob.residual_jac(z)
            _, s, Vt = np.linalg.svd(J)
            N = Vt[int((s > s[0] * 1e-12).sum()):].T
            y = rng.standard_normal(N.shape[1])
            zn, ok = correct(prob, z + sig * N @ (y / np.linalg.norm(y)))
            ok = ok and bool(np.all(np.isfinite(zn)))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            ok = False
        if not ok:
            sig *= 0.8; continue
        fn = f(zn)
        if fn < fz or rng.random() < np.exp(-(fn - fz) / T):
            z, fz = zn, fn; sig = min(sig * 1.2, 0.3)
            if fz < best[0]:
                best = (fz, z.copy())
        else:
            sig = max(sig * 0.9, 1e-4)
        if best[0] < -1e-3:
            break
    zb = best[1]
    if best[0] > 0:  # finish locally
        zb, m = lp_push(prob, zb, steps=2000, r=0.01)
        best = (-float(m), zb)
    from maxmin import canonicalize
    zb = canonicalize(prob, zb)
    ok, why = prob.valid(zb)
    return {"file": path, "index": idx, "seed": seed, "margin": -best[0], "valid_basic": bool(ok), "why": why,
            "z": list(map(float, zb))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("lpfile")
    ap.add_argument("--pick", nargs="+", default=[])
    ap.add_argument("--maxmin", nargs="+", default=[], help="maxmin.py result files: take the --top best by margin")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--walkers", type=int, default=12)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--T0", type=float, default=0.05)
    ap.add_argument("--sigma", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    lp = json.load(open(a.lpfile)) if a.lpfile != "-" else []
    jobs = []
    for path in a.maxmin:
        d = json.load(open(path))
        recs = sorted(d["results"], key=lambda r: -r["margin_after"])[:a.top]
        for r in recs:
            for w in range(a.walkers):
                jobs.append((os.path.basename(path), r["index"], r["z"], 5000 + 100 * int(r["index"]) + w, a.steps,
                             a.T0, a.sigma))
    for p in a.pick:
        pm, idx = p.split(":")
        r = next(r for r in lp if r["pm"] == pm and r["index"] == int(idx))
        for w in range(a.walkers):
            jobs.append((r["file"], r["index"], r["z"], 5000 + 100 * int(idx) + w, a.steps, a.T0, a.sigma))
    res = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(walk, jobs):
            res.append(r)
            print(f"{r['file']} #{r['index']} seed {r['seed']}: margin {r['margin']:.4g} valid={r['valid_basic']} {r['why']}",
                  flush=True)
            json.dump(res, open(a.out, "w"))
    print("positive:", sum(r["margin"] > 0 for r in res), "of", len(res))


if __name__ == "__main__":
    main()
