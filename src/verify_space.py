"""Verify an element whose space comes from spaceopt.py (rows of homogenized monomial coefficients).

Checks: P_p contained in U; exactness Q(u q) = int(u q) for every basis function u and
every q in P_{p-2}; unisolvence on all nodes; face conformity (trace space on x3 = 0
has dimension = number of face nodes and is unisolvent on them); then the Laplace
eigenvalue convergence test on Kuhn meshes. The basis is made L2-orthonormal
first (exact Gram matrix), which keeps the nodal Vandermonde well conditioned.
"""

import argparse
import json
import os
import numpy as np

from mlcore import monomials, simplex_integral
from fem_test import load_element, assemble, smallest_eig, bloch_lambda_max
from spaceopt import homog_vec, stiffness_monomials


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("spacefile")
    ap.add_argument("--N", type=str, default="1,2")
    a = ap.parse_args()
    e, _, X, W = load_element(a.element)
    sp = json.load(open(a.spacefile))
    U = np.array(sp["space_rows_homog_D"])
    mons = [tuple(m) for m in sp["monomials"]]
    D = sp["D"]
    col = {m: i for i, m in enumerate(mons)}
    p = e["degree"]
    n = U.shape[0]
    print(f"{e['name']} with optimized space {os.path.basename(a.spacefile)}: dim {n}, nodes {len(W)}, degree {D}")
    # P_p in U
    P = np.array([homog_vec(m, D, col) for m in monomials(p, 4)])
    Q, _ = np.linalg.qr(U.T)
    res = P.T - Q @ (Q.T @ P.T)
    print(f"P_{p} in U: max residual {np.abs(res).max() / np.abs(P).max():.2e}")
    # exactness
    MX = np.prod(X[:, None, :] ** np.array(mons, dtype=float)[None], axis=2)
    worst = 0.0
    for q in monomials(p - 2, 4):
        qv = np.prod(X ** np.array(q, dtype=float), axis=1)
        exact_m = np.array([float(simplex_integral(tuple(x + y for x, y in zip(m, q)), 3)) for m in mons])
        quad = (U @ MX.T) @ (W * qv)
        ex = U @ exact_m
        scale = np.abs(U) @ exact_m
        worst = max(worst, (np.abs(quad - ex) / scale).max())
    print(f"exactness on U x P_{p - 2}: max relative error {worst:.2e}")
    # L2-orthonormalize
    Gm = np.array([[float(simplex_integral(tuple(x + y for x, y in zip(mi, mj)), 3)) for mj in mons] for mi in mons])
    Gu = U @ Gm @ U.T
    L = np.linalg.cholesky(Gu)
    Uo = np.linalg.solve(L, U)
    V = MX @ Uo.T
    sv = np.linalg.svd(V, compute_uv=False)
    print(f"unisolvence (orthonormal basis): sigma_min/sigma_max {sv[-1] / sv[0]:.3e}, cond {sv[0] / sv[-1]:.3e}")
    # face trace on x3 = 0
    face_idx = [i for i, m in enumerate(mons) if m[3] == 0]
    T = U[:, face_idx]
    st = np.linalg.svd(T, compute_uv=False)
    tdim = int((st > 1e-9 * st[0]).sum())
    fn = np.abs(X[:, 3]) < 1e-14
    Tv = MX[fn][:, face_idx] @ T.T
    sf = np.linalg.svd(Tv, compute_uv=False)
    rank_f = int((sf > 1e-10 * sf[0]).sum())
    print(f"face trace: dim {tdim}, face nodes {fn.sum()}, rank of trace values at face nodes {rank_f}")
    # stiffness and convergence
    S = stiffness_monomials(mons, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                                               "scratch", f"stiff_mon_D{D}.npy"))
    Cl = np.linalg.solve(V, np.eye(n))
    Phi = Cl.T @ Uo
    Sl = np.einsum("ik,abkl,jl->abij", Phi, S, Phi, optimize=True)
    print(f"Bloch lambda_max*h^2 (periodic N=1, theta in {{0,pi}}^3): {bloch_lambda_max(X, W, Sl):.5g}", flush=True)
    exact = 3 * np.pi ** 2
    prev = None
    for N in [int(x) for x in a.N.split(",")]:
        K, M, ndof = assemble(N, X, W, Sl)
        lam = smallest_eig(K, M)
        err = abs(lam - exact) / exact
        rate = "" if prev is None else f" rate {np.log(prev[1] / err) / np.log(N / prev[0]):.2f}"
        lm_ = getattr(smallest_eig, "lmax", None)
        cfl = "" if lm_ is None else f", lambda_max*h^2 {lm_ / N ** 2:.5g}"
        print(f"N={N}: dofs {ndof}, lambda1 rel error {err:.3e}{rate}{cfl}", flush=True)
        prev = (N, err)


if __name__ == "__main__":
    main()
