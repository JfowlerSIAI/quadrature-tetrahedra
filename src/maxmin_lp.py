"""Trust-region LP continuation toward positivity for saved exact solutions (from maxmin.py).

At each step: tangent basis N of the solution family (null space of dF/dz); solve
    max s  subject to  m(z) + Jm N y >= s,  |y|_inf <= r
with scipy linprog; move z + N y, Gauss-Newton back onto F = 0, accept if the hard
minimum margin improved, else shrink r.
"""

import argparse
import json
import numpy as np
from scipy.optimize import linprog

from maxmin import setup, _G, margins, correct
from mlsearch import unisolvence


def lp_push(prob, z, steps=3000, r=0.05):
    m = margins(prob, z)[0]
    for it in range(steps):
        m, Jm = margins(prob, z)
        if m.min() > 1e-3:
            break
        _, J = prob.residual_jac(z)
        _, s, Vt = np.linalg.svd(J)
        rank = int((s > s[0] * 1e-12).sum())
        N = Vt[rank:].T
        k = N.shape[1]
        G = Jm @ N  # margin change per tangent coordinate
        scale = np.maximum(np.abs(m), 1.0)  # relative margins so huge negatives do not dominate wrongly
        # variables (y_1..y_k, s): maximise s  s.t.  (m + G y)/scale >= s
        c = np.zeros(k + 1)
        c[-1] = -1.0
        A_ub = np.hstack([-G / scale[:, None], np.ones((len(m), 1))])
        b_ub = m / scale
        bounds = [(-r, r)] * k + [(None, None)]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            r *= 0.5
            continue
        zn, ok = correct(prob, z + N @ res.x[:k])
        if ok and margins(prob, zn)[0].min() > m.min():
            z = zn
            r = min(r * 1.5, 0.2)
        else:
            r *= 0.5
            if r < 1e-8:
                break
    return z, margins(prob, z)[0].min()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("infile")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.load(open(a.infile))
    setup(data["spec"])
    prob, space = _G["prob"], _G["space"]
    out = []
    for rec in data["results"]:
        z = np.array(rec["z"])
        m0 = margins(prob, z)[0].min()
        z2, m1 = lp_push(prob, z)
        ok, why = prob.valid(z2)
        u = unisolvence(space, prob.nodes(z2)[0]) if ok else 0.0
        valid = bool(ok and u > 1e-13)
        print(f"solution {rec['index']}: margin {m0:.4g} -> {m1:.4g} valid={valid} {why}", flush=True)
        out.append({"index": rec["index"], "margin_before": float(m0), "margin_after": float(m1),
                    "valid": valid, "why": why, "unisolvence": float(u), "z": list(map(float, z2))})
    json.dump({"spec": data["spec"], "results": out}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
