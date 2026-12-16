"""Check published tetrahedral rules (Cubature Atlas JSON) as stiffness rules for our elements.

Each rule: Cartesian nodes on the unit reference tetrahedron, weights summing to 1/6.
Reports the exactness degree (max relative error over all barycentric monomials of degree
D), positivity, interior, and C7 (spurious-free) for each named element.

  python src/stiffness_tables.py results/stiffness/atlas/RULE.json [RULE.json ...] --elements ML5n129,ML6n298
"""

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import monomials, simplex_integral
import stiffness_rule as sr
from stiffness_search import spurious_free


def load_rule(path):
    d = json.load(open(path))
    x = np.array(d["nodes"], dtype=float)
    X = np.column_stack([1 - x.sum(1), x])  # barycentric (l0, l1, l2, l3), xi_a = l_a
    W = np.array(d["weights"], dtype=float) * 6.0  # volume 1
    return d, X, W


def exactness_error(X, W, D):
    """Max relative error over all homogeneous barycentric monomials of degree D (spans P_D)."""
    err = 0.0
    for e in monomials(D, 4):
        q = W @ np.prod(X ** np.array(e, dtype=float), axis=1)
        ex = float(simplex_integral(e, 3))
        err = max(err, abs(q - ex) / ex)
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rules", nargs="+")
    ap.add_argument("--elements", default="")
    a = ap.parse_args()
    spaces = {n: sr.element_space(n)[1] for n in a.elements.split(",") if n}
    for path in a.rules:
        d, X, W = load_rule(path)
        D = d["degree"]
        out = {"rule": d["id"], "points": len(W), "degree": D, "symmetry": d.get("symmetry", "?"),
               "exact_err_D": exactness_error(X, W, D), "exact_err_D+1": exactness_error(X, W, D + 1),
               "min_weight_x_n": float(W.min() * len(W)), "min_bary": float(X.min())}
        for n, sp in spaces.items():
            ok, r2, r1 = spurious_free(sp, X)
            out[f"C7_{n}"] = [ok, float(f"{r2:.3g}"), float(f"{r1:.3g}")]
        print(json.dumps(out), flush=True)



# ---------------------------------------------------------------- orbit structure

def orbit_decomposition(X, W, tol=1e-9):
    """Group a fully symmetric rule into orbits. Returns a list of (type, params, weight)
    in the stiffness_search parametrization, or raises if the rule is not fully symmetric."""
    from stiffness_search import INTERIOR, SIZE
    reps, first = {}, {}
    for x, w in zip(X, W):
        key = tuple(np.round(sorted(x), 9))
        reps.setdefault(key, []).append(w)
        first.setdefault(key, x)
    out = []
    for key, ws in reps.items():
        s = np.array(key)  # ascending
        distinct = len({round(v, 7) for v in s})
        n = len(ws)
        if n == 1:
            out.append(("C", [], ws[0]))
        elif n == 4:  # (a,a,a,1-3a): params [a]
            a = s[0] if abs(s[0] - s[1]) < 1e-7 else s[3]
            out.append(("I4", [float(a)], ws[0]))
        elif n == 6:  # (a,a,1/2-a,1/2-a): rep A[[1],[1],[-1],[-1]] + [0,0,.5,.5] -> (t,t,.5-t,.5-t)
            out.append(("I6", [float(s[0])], ws[0]))
        elif n == 12 and len(np.unique(np.round(s, 7))) == 4:
            # chiral orbit (F29): the 12 rotations of a point with 4 distinct coordinates (A91, MPC203)
            x = first[key]
            out.append(("R12", [float(x[0]), float(x[1]), float(x[2])], ws[0]))
        elif n == 12:  # (a,a,b,1-2a-b): rep (t0,t0,t1,1-2t0-t1)
            vals, cnt = np.unique(np.round(s, 7), return_counts=True)
            a = vals[cnt == 2][0]
            others = [v for v in s if abs(v - a) > 1e-7]
            out.append(("I12", [float(a), float(others[0])], ws[0]))
        elif n == 24:
            out.append(("I24", [float(s[0]), float(s[1]), float(s[2])], ws[0]))
        else:
            raise ValueError(f"orbit of size {n}")
        assert max(ws) - min(ws) < 1e-9 * max(1, abs(ws[0])), "weights differ in an orbit"
    order = {n: i for i, n in enumerate(INTERIOR)}
    out.sort(key=lambda o: order[o[0]])
    return out


if __name__ == "__main__":
    main()
