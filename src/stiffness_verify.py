"""Verify a stiffness quadrature rule for a mass-lumped element (Geevers et al. 2019, C6-C8).

Checks, with the rule's points X' and weights w':
  C6   min weight, min barycentric coordinate;
  C8   max relative error of sum w' (d_a b_k) l^g against the exact integral, for every basis
       monomial b_k of U, direction a and monomial l^g of degree <= p-1 (not symmetrized);
  C7   nullity of the quadrature reference stiffness (must be 1: the constants);
and compares the quadrature stiffness with exact integration on
  - the periodic Bloch spectrum: lambda_max*h^2 and the dispersion error at |k|h = 2, 3;
  - the Dirichlet unit-cube Laplacian on Kuhn meshes: worst relative error of the eigenvalues up
    to mode (2,2,2) and lambda_max (as cost_compare.py).
Lagrange gradients at the points are computed in 40-digit decimal arithmetic.

  python src/stiffness_verify.py results/elements/ML4n72.json results/stiffness/ML4n72-stiffness-q54.json --N 1,2,3
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from decimal import Decimal, getcontext
import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import monomials, simplex_integral
from fem_test import load_element, reference_matrices_hp
from cost_compare import assemble_sparse, spectrum
from p6_dispersion import bloch_ops, DIRS


def load_rule(path):
    """Barycentric points (n, 4) and weights (volume 1) from our rule JSON or a Cubature Atlas JSON."""
    d = json.load(open(path))
    if "points_barycentric" in d:
        return d.get("name", os.path.basename(path)), np.array(d["points_barycentric"]), np.array(d["weights_volume1"])
    x = np.array(d["nodes"], dtype=float)
    return d["id"], np.column_stack([1 - x.sum(1), x]), np.array(d["weights"], dtype=float) * 6.0


def dmono(alpha, a):
    """d/dxi_a (xi_a = l_a, a = 1..3) of l^alpha: list of (coef, exps)."""
    out = []
    for i, s in ((a, 1), (0, -1)):
        if alpha[i]:
            e = list(alpha)
            e[i] -= 1
            out.append((s * alpha[i], tuple(e)))
    return out


def c8_error(space, p, Xq, Wq):
    worst, scale = 0.0, 0.0
    gs = [g for k in range(p) for g in monomials(k, 4)]
    for b in space.basis:
        for a in (1, 2, 3):
            terms = dmono(b, a)
            for g in gs:
                ex, q = 0.0, 0.0
                for c, e in terms:
                    f = tuple(x + y for x, y in zip(e, g))
                    ex += c * float(simplex_integral(f, 3))
                    q += c * (Wq @ np.prod(Xq ** np.array(f, dtype=float), axis=1))
                worst = max(worst, abs(q - ex))
                scale = max(scale, abs(ex))
    return worst / scale


def lagrange_gradients_hp(space, X, Xq, digits=40, plane=True):
    """G[a] (nq, n): d/dxi_{a+1} of the Lagrange basis (nodes X) at the points Xq.
    plane: nodes and points on sum(l) = 1 exactly (fem_test.bary_decimal)."""
    from fem_test import bary_decimal
    getcontext().prec = digits
    basis = space.basis
    n = len(basis)
    Xd = bary_decimal(X, plane)

    def pw(x, e):
        return x ** e if e else Decimal(1)

    def mono(x, e):
        r = Decimal(1)
        for i in range(4):
            if e[i]:
                r *= pw(x[i], e[i])
        return r

    M = [[mono(x, a) for a in basis] + [Decimal(int(i == j)) for j in range(n)] for i, x in enumerate(Xd)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        inv = 1 / M[c][c]
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                Mc = M[c]
                M[r] = [vr - f * vc for vr, vc in zip(M[r], Mc)]
    C = np.array([row[n:] for row in M], dtype=object)  # phi_j = sum_k C[k, j] b_k
    Xqd = bary_decimal(Xq, plane)
    G = []
    for a in (1, 2, 3):
        Gm = np.empty((len(Xq), n), dtype=object)
        for k, b in enumerate(basis):
            terms = dmono(b, a)
            for q, x in enumerate(Xqd):
                s = Decimal(0)
                for c, e in terms:
                    s += c * mono(x, e)
                Gm[q, k] = s
        G.append(Gm.dot(C).astype(float))
    return G


def quad_stiffness(G, Wq):
    """Sl[a, b] = (1/6) sum_q w_q dphi_i/dxi_a dphi_j/dxi_b (reference volume 1/6)."""
    Sl = np.zeros((3, 3, G[0].shape[1], G[0].shape[1]))
    for a in range(3):
        for b in range(3):
            Sl[a, b] = (G[a] * Wq[:, None]).T @ G[b] / 6.0
    return Sl


def bloch(X, W, Sl, p):
    A, n = bloch_ops(X, W, Sl)
    lmax = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
    errs = {k: max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k * k) / (k * k)
                   for d in DIRS) for k in (2.0, 3.0)}
    return {"bloch_lambda_max": float(lmax), "disp_err_k2": float(errs[2.0]), "disp_err_k3": float(errs[3.0])}


def mesh(X, W, Sl, N):
    K, M, ndof = assemble_sparse(N, X, W, Sl)
    ex = np.sort([np.pi ** 2 * (i * i + j * j + k * k) for i in range(1, 12) for j in range(1, 12)
                  for k in range(1, 12)])
    m = int(np.searchsorted(ex, 12 * np.pi ** 2 * (1 + 1e-12), side="right"))
    low, top = spectrum(K, M, m)
    return {"N": N, "dofs": ndof, "rel_error": float(np.max(np.abs(low - ex[:m]) / ex[:m])),
            "lambda1_error": float(abs(low[0] - ex[0]) / ex[0]), "lambda_max": float(top)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("rules", nargs="+")
    ap.add_argument("--N", default="1,2")
    ap.add_argument("--no-exact", action="store_true", help="skip the exact-integration baseline")
    ap.add_argument("--out")
    a = ap.parse_args()
    e, space, X, W = load_element(a.element)
    p = e["degree"]
    Ns = [int(x) for x in a.N.split(",") if x]
    results = []
    runs = [] if a.no_exact else [("exact", None, None)]
    runs += [load_rule(r) for r in a.rules]
    for name, Xq, Wq in runs:
        t0 = time.time()
        r = {"element": e["name"], "rule": name}
        if Xq is None:
            Sl, _ = reference_matrices_hp(space, X, W)
        else:
            r.update({"points": int(len(Wq)), "min_weight_x_n": float(Wq.min() * len(Wq)),
                      "min_bary": float(Xq.min()), "weight_sum_err": float(abs(Wq.sum() - 1)),
                      "c8_rel_error": float(c8_error(space, p, Xq, Wq))})
            Sl = quad_stiffness(lagrange_gradients_hp(space, X, Xq), Wq)
        Kref = Sl[0, 0] + Sl[1, 1] + Sl[2, 2]
        ev = np.linalg.eigvalsh((Kref + Kref.T) / 2)
        r["ref_stiffness_nullity"] = int(np.sum(np.abs(ev) < 1e-9 * ev[-1]))
        r["ref_stiffness_min_nonzero"] = float(ev[1] / ev[-1])
        r.update(bloch(X, W, Sl, p))
        r["mesh"] = [mesh(X, W, Sl, N) for N in Ns]
        r["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(r), flush=True)
        results.append(r)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
