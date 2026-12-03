"""Widen the feasibility margins of a valid solution along its solution family (trust-region LP,
no stopping threshold) and track the reference-element lambda_max(M^-1 K) along the way."""
import json, sys
import numpy as np
from scipy.optimize import linprog
from maxmin import setup, _G, margins, correct
from fem_test import reference_matrices


def ref_lmax(space, X, W):
    Sl = reference_matrices(space, X, W)
    K = np.einsum("ab,abij->ij", np.eye(3), Sl)
    s = 1 / np.sqrt(W / 6.0)
    return float(np.linalg.eigvalsh(K * s[:, None] * s[None, :])[-1])


def main():
    src, zfile, out = sys.argv[1:4]
    data = json.load(open(src))
    setup(data["spec"])
    prob, space = _G["prob"], _G["space"]
    z = np.array(json.load(open(zfile)))
    r, hist = 0.01, []
    best = None
    for it in range(4000):
        m, Jm = margins(prob, z)
        if it % 25 == 0:
            X, W = prob.nodes(z)
            lm = ref_lmax(space, X, W)
            hist.append({"it": it, "min_margin": float(m.min()), "min_weight": float(W.min()), "lmax": lm})
            print(hist[-1], flush=True)
            if best is None or lm < best[0]:
                best = (lm, z.copy())
        _, J = prob.residual_jac(z)
        _, s, Vt = np.linalg.svd(J)
        N = Vt[int((s > s[0] * 1e-12).sum()):].T
        k = N.shape[1]
        G = Jm @ N
        res = linprog(np.r_[np.zeros(k), -1.0], A_ub=np.hstack([-G, np.ones((len(m), 1))]), b_ub=m,
                      bounds=[(-r, r)] * k + [(None, None)], method="highs")
        if not res.success:
            r *= 0.5
            continue
        zn, ok = correct(prob, z + N @ res.x[:k])
        if ok and margins(prob, zn)[0].min() > m.min() + 1e-9:
            z, r = zn, min(r * 1.5, 0.1)
        else:
            r *= 0.5
            if r < 1e-7:
                break
    X, W = prob.nodes(z)
    hist.append({"it": "final", "min_margin": float(margins(prob, z)[0].min()), "min_weight": float(W.min()),
                 "lmax": ref_lmax(space, X, W), "valid": prob.valid(z)})
    print(hist[-1])
    json.dump({"history": hist, "z_final": list(map(float, z)), "z_best_lmax": list(map(float, best[1])),
               "best_lmax": best[0]}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
