"""Collect exact solutions of an underdetermined pattern and push them toward positivity.

Phase 1 (parallel): random starts with the fast VarPro + polish path; every exact
solution is kept whether or not it is valid.
Phase 2: for each exact solution, projected-gradient ascent along the solution family
on a soft minimum of the feasibility margins
    n * w_i                       (weights, scaled by the node count)
    nonstructural barycentric coordinates of each orbit representative,
followed after every step by a Gauss-Newton correction back onto F(z) = 0. A solution
whose hard minimum margin becomes positive is re-checked with Problem.valid and
unisolvence and reported.
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
import numpy as np

from mlcore import Space, generators_from_spec, invariant_equations, EquationSystem, orbit_types
from mlsearch import Problem, parse_partitions, unisolvence, POLISH_GATE

try:
    from mlfast import FastProblem
except ImportError:
    FastProblem = None

_G = {}


def setup(spec):
    d, p = spec["d"], spec["p"]
    if spec.get("pm"):
        space = Space(d, pm=tuple(int(x) for x in spec["pm"].split(",")))
    else:
        space = Space(d, gens=generators_from_spec(d, p, parse_partitions(spec["extras"])))
    D, rows = invariant_equations(space, p - 2, "new")
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in spec["pattern"] for _ in range(k)]
    prob = Problem(EquationSystem(d, D, rows), orbits)
    _G.update(space=space, prob=prob, fast=FastProblem(prob) if FastProblem else None)


def collect(args):
    seed, starts, iters = args
    prob, fast = _G["prob"], _G["fast"]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(starts):
        z0 = prob.random_start(rng)
        t, fvp = fast.lm_varpro(z0[:prob.np], iters)
        if fvp > POLISH_GATE:
            continue
        z, f = fast.lm_full(np.concatenate([t, fast.varpro_weights(t)]), 100)
        if f < 1e-24:
            out.append(list(map(float, z)))
    return out


def margins(prob, z):
    """Feasibility margins m(z) (linear in z) and their Jacobian."""
    n_nodes = sum(o.size for o in prob.orbits)
    rows, jac = [], []
    col = 0
    ts, w = prob.split(z)
    for o, t in zip(prob.orbits, ts):
        rep = o.rep(t)
        for i in range(o.d + 1):
            if o.nparams and np.any(o.A[i] != 0):
                g = np.zeros(prob.nunk)
                g[col:col + o.nparams] = o.A[i]
                rows.append(rep[i])
                jac.append(g)
        col += o.nparams
    for k in range(prob.nw):
        g = np.zeros(prob.nunk)
        g[prob.np + k] = n_nodes
        rows.append(w[k] * n_nodes)
        jac.append(g)
    return np.array(rows), np.array(jac)


def canonicalize(prob, z):
    """Map each orbit's parameters to the canonical region of its type without changing the node set.
    Margins only see barycentric positivity, so a walk can drift to an equivalent parametrization (an E
    orbit with t > 1/2 is the same nodes as 1 - t) that OrbitType.check rejects. For each orbit failing its
    check, try the parameters of every permuted representative and keep one that passes."""
    from itertools import permutations
    z = np.array(z, dtype=float)
    col = 0
    for o in prob.orbits:
        k = o.nparams
        t = z[col:col + k]
        if k and not o.check(t):
            r = o.rep(t)
            for perm in set(permutations(range(o.d + 1))):
                t2 = np.linalg.lstsq(o.A, r[list(perm)] - o.b, rcond=None)[0]
                if np.abs(o.A @ t2 + o.b - r[list(perm)]).max() < 1e-12 and o.check(t2):
                    z[col:col + k] = t2
                    break
        col += k
    return z


def correct(prob, z, iters=20):
    for _ in range(iters):
        R, J = prob.residual_jac(z)
        if np.abs(R).max() < 1e-15:
            return z, True
        try:
            z = z + np.linalg.lstsq(J, -R, rcond=None)[0]
        except np.linalg.LinAlgError:
            return z, False
        if not np.all(np.isfinite(z)):
            return z, False
    R, _ = prob.residual_jac(z)
    return z, bool(np.abs(R).max() < 1e-13)


def push(prob, z, steps=400, beta=60.0, step0=0.02):
    best_m = margins(prob, z)[0].min()
    step = step0
    for it in range(steps):
        m, Jm = margins(prob, z)
        if m.min() > 1e-3:
            break
        wts = np.exp(-beta * (m - m.min()))
        wts /= wts.sum()
        grad = wts @ Jm  # gradient of the soft minimum
        _, J = prob.residual_jac(z)
        # project onto the null space of J (tangent of the solution family)
        _, s, Vt = np.linalg.svd(J)
        rank = int((s > s[0] * 1e-12).sum())
        N = Vt[rank:].T
        dz = N @ (N.T @ grad)
        if np.linalg.norm(dz) < 1e-14:
            break
        zn, ok = correct(prob, z + step * dz / np.linalg.norm(dz))
        if ok and margins(prob, zn)[0].min() > m.min():
            z = zn
            step = min(step * 1.5, 0.1)
            best_m = margins(prob, z)[0].min()
        else:
            step *= 0.5
            if step < 1e-7:
                break
    return z, best_m


def phase2(args):
    """Push one exact solution toward positivity and check validity (runs in a pool worker)."""
    i, z = args
    prob, space = _G["prob"], _G["space"]
    z = np.array(z)
    m0 = margins(prob, z)[0].min()
    z2, m1 = push(prob, z)
    z2 = canonicalize(prob, z2)
    ok, why = prob.valid(z2)
    X, W = prob.nodes(z2)
    u = unisolvence(space, X) if ok else 0.0
    return {"index": i, "margin_before": float(m0), "margin_after": float(m1), "valid": bool(ok and u > 1e-13),
            "why": why, "unisolvence": float(u), "z": list(map(float, z2))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--pm", type=str, default="")
    ap.add_argument("--extras", type=str, default="")
    ap.add_argument("--pattern", type=str, required=True)
    ap.add_argument("--starts", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=900000)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()
    spec = {"d": a.d, "p": a.p, "pm": a.pm, "extras": a.extras, "pattern": json.loads(a.pattern)}
    setup(spec)
    prob, space = _G["prob"], _G["space"]
    t0 = time.time()
    jobs = [(a.seed0 + i, a.chunk, a.iters) for i in range(a.starts // a.chunk)]
    exact = []
    with Pool(a.workers, initializer=setup, initargs=(spec,)) as pool:
        for r in pool.imap_unordered(collect, jobs):
            exact.extend(r)
    print(f"phase 1: {len(exact)} exact solutions from {a.starts} starts in {time.time() - t0:.0f}s",
          flush=True)
    with Pool(a.workers, initializer=setup, initargs=(spec,)) as pool:
        results = []
        for rec in pool.imap(phase2, enumerate(exact), chunksize=4):
            results.append(rec)
            print(f"  solution {rec['index']}: min margin {rec['margin_before']:.4g} -> {rec['margin_after']:.4g}"
                  f"  valid={rec['valid']} {rec['why']}", flush=True)
    json.dump({"spec": spec, "command": " ".join(sys.argv), "results": results}, open(a.out, "w"), indent=1)
    print(f"valid: {sum(r['valid'] for r in results)} of {len(results)}")


if __name__ == "__main__":
    main()
