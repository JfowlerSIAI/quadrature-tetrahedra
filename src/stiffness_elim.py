"""Orbit elimination: shrink a fully symmetric published rule to a stiffness rule (C6-C8).

A full degree-D symmetric rule satisfies the element's C8 system, which has fewer
equations (neq) than the rule has parameters. Remove orbits whose parameter count fits the
slack (params - neq), re-solve C8 by Levenberg-Marquardt from the remaining orbits, and keep
results with positive weights, interior distinct points and C7. Repeat greedily (best first).

  python src/stiffness_elim.py results/stiffness/atlas/CA-T3-15-209-PI-CH.json ML6n272 --out ...
"""

import argparse
import json
import os
import sys
from itertools import combinations
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import EquationSystem, orbit_types
from mlsearch import Problem, lm
import stiffness_rule as sr
from stiffness_search import equations, INTERIOR, NPAR, SIZE, spurious_free, rule_points
from stiffness_tables import load_rule, orbit_decomposition


def to_problem(eqs, orbits):
    from stiffness_chiral import rule_orbit_types, make_problem
    ot = rule_orbit_types()
    orbits = sorted(orbits, key=lambda o: INTERIOR.index(o[0]))
    prob = make_problem(eqs, [ot[o[0]] for o in orbits])
    z = np.concatenate([np.concatenate([np.array(o[1], dtype=float) for o in orbits]),
                        np.array([o[2] for o in orbits])])
    K = tuple(sum(1 for o in orbits if o[0] == n) for n in INTERIOR)
    if K[-1] == 0:  # S4 rules keep their 5-tuple K
        K = K[:-1]
    return prob, z, K


def from_z(prob, z):
    ts, w = prob.split(z)
    return [(o.name, list(map(float, t)), float(wk)) for o, t, wk in zip(prob.orbits, ts, w)]


def try_remove(eqs, space, orbits, drop):
    keep = [o for i, o in enumerate(orbits) if i not in drop]
    prob, z0, K = to_problem(eqs, keep)
    z, f = lm(prob, z0, iters=400)
    if not np.isfinite(f) or f > 1e-24:
        return None, f"res2 {f:.1e}"
    ok, why = prob.valid(z)
    if not ok:
        return None, why
    ts, w = prob.split(z)
    X, W = rule_points(K, ts, w)
    c7, r2, r1 = spurious_free(space, X)
    if not c7:
        return None, "C7"
    return {"K": K, "npts": int(len(W)), "npar": prob.nunk, "residual2": float(f),
            "min_weight_x_n": float(w.min() * len(W)), "c7_sigma": [r2, r1],
            "orbits": from_z(prob, z)}, "ok"


def continuation(eqs, space, orbits, k, max_steps=400):
    """Walk along the C8 solution family (null space of the Jacobian) decreasing orbit k's
    weight. When some weight reaches zero, drop that orbit and polish. Returns (result, why)."""
    prob, z, K = to_problem(eqs, orbits)
    # to_problem sorts orbits; find k's new index via identity
    order = sorted(range(len(orbits)), key=lambda i: INTERIOR.index(orbits[i][0]))
    kk = order.index(k)
    z, f = lm(prob, z, iters=100)
    if f > 1e-24:
        return None, f"start res2 {f:.1e}"
    w0 = z[prob.np:].copy()
    step = 0.05
    for it in range(max_steps):
        R, J = prob.residual_jac(z)
        _, s, Vt = np.linalg.svd(J)
        rank = int(np.sum(s > 1e-10 * s[0]))
        N = Vt[rank:].T
        if N.shape[1] == 0:
            return None, "no slack"
        e = np.zeros(prob.nunk)
        e[prob.np + kk] = 1.0
        d = -N @ (N.T @ e)
        if np.linalg.norm(d) < 1e-14:
            return None, "weight fixed on family"
        d /= -d[prob.np + kk]  # unit decrease of w_k per unit t
        w = z[prob.np:]
        # step: at most `step` of w_k's start value, and stop exactly where a weight would hit 0
        t = step * w0[kk]
        dpos = np.abs(d[:prob.np]).max() if prob.np else 0.0
        if dpos * t > 0.2 * step:  # at most 0.01 barycentric movement at the default step
            t = 0.2 * step / dpos
        hits = [(w[i] / -(d[prob.np + i]), i) for i in range(prob.nw) if d[prob.np + i] < 0]
        tz, iz = min(hits)
        last = tz <= t
        t = min(t, tz)
        zn, fn = lm(prob, z + t * d, iters=50)
        if fn > 1e-22:
            step /= 2
            if step < 1e-4:
                return None, f"stalled at it {it}"
            continue
        if last or zn[prob.np + iz] < 1e-9 * w0.max():
            drop = {iz}
            keep = [(o.name, list(map(float, tt)), float(ww)) for i, (o, tt, ww) in
                    enumerate(zip(prob.orbits, *prob.split(zn))) if i not in drop]
            res, why = try_remove(eqs, space, keep, set())
            return res, f"dropped {prob.orbits[iz].name} after {it} steps: {why}"
        ts, _ = prob.split(zn)
        if not all(o.check(tt) for o, tt in zip(prob.orbits, ts)):
            return None, f"position left domain at it {it}"
        z = zn
        step = min(step * 1.5, 0.2)
    return None, "max steps"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rule")
    ap.add_argument("element")
    ap.add_argument("--out", required=True)
    ap.add_argument("--continuation", action="store_true",
                    help="walk the solution family to drive weights to zero instead of direct re-solves")
    a = ap.parse_args()
    D, rows = equations(a.element)
    eqs = EquationSystem(3, D, rows)
    neq = len(rows)
    _, space = sr.element_space(a.element)
    d, X, W = load_rule(a.rule)
    assert d["degree"] >= D
    orbits = orbit_decomposition(X, W)
    log = {"element": a.element, "D": D, "neq": neq, "start_rule": d["id"], "steps": []}
    cur = {"npts": len(W), "orbits": orbits}
    while True:
        npar = sum(NPAR[o[0]] for o in cur["orbits"])
        slack = npar - neq
        print(f"{cur['npts']} points, {npar} params, slack {slack}", flush=True)
        cands = []
        if a.continuation and slack > 0:
            for k in range(len(cur["orbits"])):
                res, why = continuation(eqs, space, cur["orbits"], k)
                print(f"  continue on {cur['orbits'][k][0]} #{k}: {why}" +
                      (f" -> {res['npts']} pts, min w*n {res['min_weight_x_n']:.3f}" if res else ""), flush=True)
                if res:
                    cands.append(res)
        for r in range(1, (0 if a.continuation else len(cur["orbits"])) + 1):
            for drop in combinations(range(len(cur["orbits"])), r):
                if sum(NPAR[cur["orbits"][i][0]] for i in drop) > slack:
                    continue
                res, why = try_remove(eqs, space, cur["orbits"], set(drop))
                names = [cur["orbits"][i][0] for i in drop]
                print(f"  drop {names}: {why}" + (f" -> {res['npts']} pts, min w*n {res['min_weight_x_n']:.3f}"
                                                  if res else ""), flush=True)
                if res:
                    cands.append(res)
        if not cands:
            break
        best = min(cands, key=lambda c: (c["npts"], -c["min_weight_x_n"]))
        log["steps"].append(best)
        cur = best
        json.dump(log, open(a.out, "w"), indent=1)
    json.dump(log, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
