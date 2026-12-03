"""Parallel simulated-annealing walks on the solution family of a valid element, minimising the
reference lambda_max with every feasibility margin >= floor. Each walker: random tangent step,
Gauss-Newton correction, Metropolis acceptance on log lambda_max. Writes the best point found.
usage: p6_anneal.py maxmin_results.json z_start.json out.json [--walkers 12] [--steps 600]
"""
import argparse, json
from multiprocessing import Pool
import numpy as np
from maxmin import setup, _G, margins, correct
from p6_lmax import stiffness_trace, lmax

_S = {}


def init(spec):
    setup(spec)
    _S["S"] = stiffness_trace(_G["space"])


def walk(args):
    seed, z0, steps, floor, T0, sig0 = args
    prob, space, S = _G["prob"], _G["space"], _S["S"]
    rng = np.random.default_rng(seed)

    def f(z):
        if margins(prob, z)[0].min() < floor:
            return np.inf
        X, W = prob.nodes(z)
        return np.log(lmax(space, S, X, W))
    z = np.array(z0); fz = f(z); best = (fz, z.copy()); sig = sig0; acc = 0
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-3
        _, J = prob.residual_jac(z)
        _, s, Vt = np.linalg.svd(J)
        N = Vt[int((s > s[0] * 1e-12).sum()):].T
        y = rng.standard_normal(N.shape[1])
        zn, ok = correct(prob, z + sig * N @ (y / np.linalg.norm(y)))
        if not ok:
            sig *= 0.8; continue
        fn = f(zn)
        if np.isfinite(fn) and (fn < fz or rng.random() < np.exp(-(fn - fz) / T)):
            z, fz = zn, fn; acc += 1; sig = min(sig * 1.2, 0.3)
            if fz < best[0]:
                best = (fz, z.copy())
        else:
            sig = max(sig * 0.9, 1e-4)
    return float(np.exp(best[0])), list(map(float, best[1])), seed, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("zfile"); ap.add_argument("out")
    ap.add_argument("--floor", type=float, default=0.005)
    ap.add_argument("--walkers", type=int, default=12)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--T0", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.05)
    a = ap.parse_args()
    data = json.load(open(a.src))
    z0 = json.load(open(a.zfile))
    if isinstance(z0, dict):
        z0 = z0["z"]
    jobs = [(1000 + i, z0, a.steps, a.floor, a.T0, a.sigma) for i in range(a.walkers)]
    with Pool(a.walkers, initializer=init, initargs=(data["spec"],)) as pool:
        res = sorted(pool.map(walk, jobs))
    for r in res:
        print(f"walker {r[2]}: best lmax {r[0]:.6g} (accepted {r[3]})")
    json.dump({"best_lmax": res[0][0], "z": res[0][1], "all": [[r[0], r[2]] for r in res], "floor": a.floor},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
