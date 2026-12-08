"""Direct search of stiffness-rule configurations near known rules (degree 15/16).

Plain random starts (stiffness_search.py) essentially never converge at degree 15: 5,000 starts in
Chuluunbaatar's own 209-point configuration give no exact solution at all. This searches the
configurations K' near a seed rule's configuration K: every K' reachable by removing up to `--remove`
orbits and adding up to `--add` orbits (any interior types), with params >= equations and at most
--max-points points. Each start keeps the surviving seed orbits (a random choice of which to remove),
draws the added orbits at random, perturbs all positions by a random sigma in --sigmas, re-solves the
weights by least squares, and runs Levenberg-Marquardt on the full C8 system. Accepted rules are exact,
positive, interior, distinct and spurious-free (C7), as in stiffness_search.py.

At degree 15 the C8 Jacobian at Chuluunbaatar's 209-point rule has condition ~1.4e7, and LM reconverges
from position perturbations of 0.003 but never from 0.01 (2,000 iterations); use small --sigmas and
--iters >= 1000 there.

Unlike stiffness_elim.py, K' need not be a sub-configuration of K: orbits can change type and the
search can add points (to reach configurations with more slack) as well as remove them.

  python src/stiffness_neighbors.py ML6n298 results/stiffness/atlas/CA-T3-15-209-PI-CH.json \
      --max-points 209 --remove 2 --add 1 --starts 200 --out results/stiffness/fam/nb_ML6n298.json
"""

import argparse
import json
import os
import sys
import time
from itertools import product
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import EquationSystem, orbit_types, generic_params
from mlsearch import Problem, lm
import stiffness_rule as sr
from stiffness_search import equations, INTERIOR, NPAR, SIZE, spurious_free, rule_points, dedupe
from stiffness_verify import load_rule
from stiffness_tables import orbit_decomposition

_G = {}


def _init(element, seeds):
    D, rows = equations(element)
    _G["eqs"] = EquationSystem(3, D, rows)
    _G["ot"] = {o.name: o for o in orbit_types(3)}
    _G["space"] = sr.element_space(element)[1]
    _G["seeds"] = seeds


def neighbors(K0, neq, max_points, n_remove, n_add):
    out = set()
    rng = [range(-n_remove, n_add + 1)] * 5
    for dK in product(*rng):
        rem = -sum(d for d in dK if d < 0)
        add = sum(d for d in dK if d > 0)
        if rem > n_remove or add > n_add or (rem == 0 and add == 0):
            continue
        K = tuple(k + d for k, d in zip(K0, dK))
        if min(K) < 0 or K[0] > 1:
            continue
        npts = sum(k * SIZE[n] for k, n in zip(K, INTERIOR))
        npar = sum(k * NPAR[n] for k, n in zip(K, INTERIOR))
        if npts <= max_points and npar >= neq:
            out.add((npts, npar, K))
    return sorted(out)


def _run(task):
    K, seed_idx, seed, starts, sigmas, iters = task
    rng = np.random.default_rng(seed)
    ot = _G["ot"]
    base = _G["seeds"][seed_idx]  # list of (type, params, weight)
    sols, reasons, best = [], {}, np.inf
    npts = sum(k * SIZE[n] for k, n in zip(K, INTERIOR))
    for s in range(starts):
        orbits = []
        for j, name in enumerate(INTERIOR):
            have = [o for o in base if o[0] == name]
            keep = rng.permutation(len(have))[:K[j]]
            for i in keep:
                orbits.append((name, np.array(have[i][1], float)))
            for _ in range(K[j] - len(keep)):
                orbits.append((name, generic_params(ot[name], rng)))
        sig = sigmas[rng.integers(len(sigmas))]
        types = [ot[n] for n, _ in orbits]
        prob = Problem(_G["eqs"], types)
        t = []
        for o, (n, p) in zip(types, orbits):
            if o.nparams:
                for _ in range(50):
                    q = p + sig * rng.standard_normal(len(p))
                    if o.check(q):
                        break
                else:
                    q = generic_params(o, rng)
                t.append(q)
        tv = np.concatenate(t) if t else np.zeros(0)
        # weights by least squares on the C8 system at these positions
        z = np.concatenate([tv, np.full(prob.nw, 1.0 / npts)])
        R, J = prob.residual_jac(z)
        w = np.linalg.lstsq(J[:, prob.np:], -(R - J[:, prob.np:] @ z[prob.np:]), rcond=None)[0]
        z[prob.np:] = w
        z, f = lm(prob, z, iters=iters)
        if not np.isfinite(f):
            continue
        best = min(best, f)
        if f > 1e-24:
            continue
        ok, why = prob.valid(z)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        ts, ws = prob.split(z)
        # store in canonical INTERIOR order (Problem keeps our order, already grouped by type)
        X, W = rule_points(K, ts, ws)
        c7 = spurious_free(_G["space"], X)
        sols.append({"K": K, "residual2": float(f), "params": [list(map(float, x)) for x in ts],
                     "weights": list(map(float, ws)), "npts": npts, "c7": bool(c7[0]),
                     "c7_sigma": [c7[1], c7[2]], "min_weight_x_n": float(ws.min() * npts),
                     "seed_rule": seed_idx, "seed": seed, "start": s, "sigma": float(sig)})
    return K, sols, float(best), reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("seeds", nargs="+", help="seed rule JSONs (fully symmetric)")
    ap.add_argument("--max-points", type=int, required=True)
    ap.add_argument("--min-points", type=int, default=0)
    ap.add_argument("--remove", type=int, default=2)
    ap.add_argument("--add", type=int, default=1)
    ap.add_argument("--max-slack", type=int, default=3)
    ap.add_argument("--starts", type=int, default=100, help="starts per chunk")
    ap.add_argument("--chunks", type=int, default=20)
    ap.add_argument("--sigmas", default="0.003,0.01,0.03")
    ap.add_argument("--iters", type=int, default=300, help="LM iterations per start")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D, rows = equations(a.element)
    neq = len(rows)
    sigmas = [float(x) for x in a.sigmas.split(",")]
    seeds, cfgs = [], {}
    for si, path in enumerate(a.seeds):
        _, X, W = load_rule(path)
        orb = orbit_decomposition(X, W)
        seeds.append([(o[0], o[1], o[2]) for o in orb])
        K0 = tuple(sum(1 for o in orb if o[0] == n) for n in INTERIOR)
        for npts, npar, K in neighbors(K0, neq, a.max_points, a.remove, a.add):
            if npts >= a.min_points and npar - neq <= a.max_slack:
                cfgs.setdefault(K, (npts, npar, []))[2].append(si)
    order = sorted(cfgs.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
    print(f"{a.element}: {neq} equations, {len(order)} configurations "
          f"({order[0][1][0] if order else '-'}..{order[-1][1][0] if order else '-'} points)", flush=True)
    log = {"element": a.element, "neq": neq, "seeds": a.seeds, "configs": [], "rules": []}
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.element, seeds)) as pool:
        for K, (npts, npar, sids) in order:
            tasks = [(K, sids[c % len(sids)], 7919 * c + 13, a.starts, sigmas, a.iters) for c in range(a.chunks)]
            sols, best, reasons = [], np.inf, {}
            for _, s, b, r in pool.imap_unordered(_run, tasks):
                sols += s
                best = min(best, b)
                for k, v in r.items():
                    reasons[k] = reasons.get(k, 0) + v
            sols = dedupe(sols)
            acc = [s for s in sols if s["c7"]]
            print(f"  {npts:4d} pts {npar:3d} par K={K} seeds {sids}: exact valid {len(sols)}, C7 ok {len(acc)}, "
                  f"best res2 {best:.1e}, rejected {reasons}" +
                  (f", best min w*n {max(s['min_weight_x_n'] for s in acc):.3f}" if acc else "") +
                  f"  [{time.time() - t0:.0f}s]", flush=True)
            log["configs"].append({"npts": npts, "npar": npar, "K": K, "valid": len(sols), "accepted": len(acc),
                                   "best_res2": best, "rejected": reasons})
            log["rules"] += sols
            json.dump(log, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
