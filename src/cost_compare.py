"""Accuracy-per-cost comparison of mass-lumped elements on the unit-cube Laplacian.

For each element and mesh N: the worst relative error over all Dirichlet eigenvalues up to a
target mode (default (2,2,2), lambda = 12 pi^2, about two wavelengths per side; matched by
index in the sorted exact spectrum, multiplicities included), the
largest eigenvalue lambda_max of M^-1 K, and a cost model for explicit time stepping
to a fixed final time:
    work per step  ~ (#elements) * (nodes per element)^2   (element-by-element matvec)
    steps          ~ sqrt(lambda_max)                      (CFL)
    cost           = work per step * steps
Reference matrices are computed in high precision (--hp path of fem_test).
"""

import argparse
import os
import json
import numpy as np

import scipy.sparse as sp
import scipy.sparse.linalg as spla
from fem_test import load_element, reference_matrices_hp, kuhn_mesh


def assemble_sparse(N, X, W, Sl):
    """Sparse Dirichlet stiffness K and lumped mass M (vector) on the Kuhn mesh."""
    tets = kuhn_mesh(N)
    keys, coords, elem = {}, [], []
    for T in tets:
        P = X @ T
        dofs = []
        for pt in P:
            key = tuple(np.round(pt * 1e8).astype(np.int64))
            if key not in keys:
                keys[key] = len(coords)
                coords.append(pt)
            dofs.append(keys[key])
        elem.append(np.array(dofs))
    coords = np.array(coords)
    interior = np.all((coords > 1e-9) & (coords < 1 - 1e-9), axis=1)
    idx = -np.ones(len(coords), dtype=int)
    idx[interior] = np.arange(interior.sum())
    n = int(interior.sum())
    I, J, V = [], [], []
    M = np.zeros(n)
    for T, dofs in zip(tets, elem):
        B = (T[1:] - T[0]).T
        detB = abs(np.linalg.det(B))
        Binv = np.linalg.inv(B)
        Ke = detB * np.einsum("ab,abij->ij", Binv @ Binv.T, Sl)
        loc = idx[dofs]
        m = loc >= 0
        li = loc[m]
        sub = Ke[np.ix_(m, m)]
        I.append(np.repeat(li, len(li)))
        J.append(np.tile(li, len(li)))
        V.append(sub.ravel())
        np.add.at(M, li, detB / 6.0 * W[m])
    K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    return K, M, len(coords)


def spectrum(K, M, m, solver="si"):
    """Lowest m eigenvalues and the largest of M^-1 K. solver "si": shift-invert Lanczos (SuperLU;
    its fill needs ~15 GB at ML5n129 N = 7); "lanczos": plain Lanczos on the smallest eigenvalues,
    matvecs only (agrees with "si" to ~1e-13 absolute in the relative error at N = 4)."""
    s = 1 / np.sqrt(M)
    D = sp.diags(s)
    A = (D @ K @ D).tocsc()
    if solver == "lanczos" and A.shape[0] > 3000:
        A = A.tocsr()
        low = np.sort(spla.eigsh(A, k=m + 3, which="SA", ncv=max(80, 4 * m), tol=1e-14,
                                 return_eigenvectors=False))[:m]
        top = spla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
        return low, top
    if A.shape[0] <= 3000:
        ev = np.linalg.eigvalsh(A.toarray())
        return ev[:m], ev[-1]
    low = np.sort(spla.eigsh(A, k=m, sigma=0.0, which="LM", return_eigenvectors=False))
    top = spla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
    return low, top


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("elements", nargs="+")
    ap.add_argument("--N", type=str, default="1,2")
    ap.add_argument("--mode", type=str, default="2,2,2")
    ap.add_argument("--out", type=str)
    ap.add_argument("--solver", choices=["si", "lanczos"], default="si",
                    help="lanczos: no factorization, for N >= 7")
    ap.add_argument("--rule", type=str, default="", help="stiffness quadrature rule JSON (default: exact)")
    ap.add_argument("--space", type=str, default="",
                    help="spaceopt.py output: use its space (exact stiffness, or --rule applied to it)")
    a = ap.parse_args()
    mode = [int(x) for x in a.mode.split(",")]
    target = np.pi ** 2 * sum(m * m for m in mode)
    rows = []
    for path in a.elements:
        e, space, X, W = load_element(path)
        if a.space and a.rule:  # F26: the rule applied to the spaceopt space (dd Lagrange gradients)
            from stiffness_family import Scorer
            from stiffness_verify import load_rule
            _, Xq, Wq = load_rule(a.rule)
            Sl = Scorer(path, (2.0, 3.0), (2.0,), None, None, a.space).stiffness(Xq, Wq)
            Sl = 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))
            e = dict(e, name=e["name"] + "+" + os.path.basename(a.space).replace(".json", ""))
        elif a.space:
            from spaceopt_score import space_stiffness
            sp = json.load(open(a.space))
            Sl = space_stiffness(X, np.array(sp["space_rows_homog_D"]), [tuple(m) for m in sp["monomials"]])
            e = dict(e, name=e["name"] + "+" + os.path.basename(a.space).replace(".json", ""))
        else:
            Sl, _ = reference_matrices_hp(space, X, W)
        if a.rule and not a.space:
            from stiffness_verify import load_rule, quad_stiffness, lagrange_gradients_hp
            _, Xq, Wq = load_rule(a.rule)
            Sl = quad_stiffness(lagrange_gradients_hp(space, X, Xq), Wq)
        for N in [int(x) for x in a.N.split(",")]:
            K, M, ndof = assemble_sparse(N, X, W, Sl)
            # index-matched against the sorted exact spectrum; worst error over all modes <= target
            ex = np.sort([np.pi ** 2 * (i * i + j * j + k * k) for i in range(1, 12) for j in range(1, 12)
                          for k in range(1, 12)])
            m = int(np.searchsorted(ex, target * (1 + 1e-12), side="right"))
            low, top = spectrum(K, M, m, a.solver)
            ev = np.concatenate([low, [top]])
            errs = np.abs(low - ex[:m]) / ex[:m]
            lam_err = float(errs.max())
            nel = 6 * N ** 3
            work = nel * len(W) ** 2
            cost = work * np.sqrt(ev[-1])
            r = {"element": e["name"], "rule": os.path.basename(a.rule) or "exact", "N": N, "dofs": ndof, "rel_error": lam_err, "modes": m,
                 "lambda_max": float(ev[-1]), "work_per_step": work, "cost": float(cost)}
            rows.append(r)
            print(json.dumps(r), flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
