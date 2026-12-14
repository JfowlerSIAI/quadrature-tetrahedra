"""Mesh eigenvalue errors below the double-precision floor (F23).

cost_compare.py's Lanczos eigenvalues of M^-1 K carry an absolute rounding error of about
eps * lambda_max (the assembled K sums element contributions that cancel to ~lambda), which
at ML5n129q N = 9 is ~2.5e-11 relative on the lowest mode: the size of the errors being measured.

Here the Lanczos eigenvectors X (m + 3 lowest) are kept and the eigenvalues refined by
Rayleigh-Ritz on span(X) with K X and the Gram matrices computed in double-double,
element by element (each element's matrix exactly as cost_compare assembles it, in double).
Ritz values are then accurate to ~|residual|^2 / gap + eps * lambda, far below the floor.

Output rows have the cost_compare keys (rel_error now the refined value) plus
rel_error_double and the signed per-mode errors of both.
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse
import json
import sys
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fem_test import load_element, reference_matrices_hp, kuhn_mesh
from stiffness_family import _two_prod, _dd_add
from bloch_hp import dd_sum0


def mesh(N, X, W, Sl):
    """Elements as (interior local mask, global interior indices, sub-matrix), K (csr), M."""
    tets = kuhn_mesh(N)
    keys, coords, elem = {}, [], []
    for T in tets:
        dofs = []
        for pt in X @ T:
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
    I, J, V, els = [], [], [], []
    M = np.zeros(n)
    for T, dofs in zip(tets, elem):  # identical arithmetic to cost_compare.assemble_sparse
        B = (T[1:] - T[0]).T
        detB = abs(np.linalg.det(B))
        Binv = np.linalg.inv(B)
        Ke = detB * np.einsum("ab,abij->ij", Binv @ Binv.T, Sl)
        loc = idx[dofs]
        m = loc >= 0
        li = loc[m]
        sub = Ke[np.ix_(m, m)]
        els.append((li, sub))
        I.append(np.repeat(li, len(li)))
        J.append(np.tile(li, len(li)))
        V.append(sub.ravel())
        np.add.at(M, li, detB / 6.0 * W[m])
    K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    return els, K, M


def kx_dd(els, Xv):
    """K @ Xv in double-double, element by element. Xv: (n, r) floats."""
    n, r = Xv.shape
    Yh, Yl = np.zeros((n, r)), np.zeros((n, r))
    for li, sub in els:
        xe = Xv[li]                                       # (k, r)
        ph, pl = _two_prod(sub[:, :, None], xe[None, :, :])  # (k, k, r)
        h, l = dd_sum0(np.moveaxis(ph, 1, 0), np.moveaxis(pl, 1, 0))  # sum over columns -> (k, r)
        Yh[li], Yl[li] = _dd_add(Yh[li], Yl[li], h, l)  # li distinct within an element
    return Yh, Yl


def gram_dd(A, Bh, Bl):
    """A^T (Bh + Bl) in double-double, rounded: (r, r)."""
    r = A.shape[1]
    G = np.zeros((r, r))
    for i in range(r):
        ph, pl = _two_prod(A[:, i:i + 1], Bh)            # (n, r)
        pl = pl + A[:, i:i + 1] * Bl
        h, l = dd_sum0(ph, pl)
        G[i] = h + l
    return 0.5 * (G + G.T)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--rule", type=str, default="", help="stiffness rule JSON (default: exact)")
    ap.add_argument("--mode", type=str, default="2,2,2")
    ap.add_argument("--out", type=str)
    ap.add_argument("--space", type=str, default="",
                    help="spaceopt.py output: its space, exact stiffness from space_hp (40-digit Lagrange, dd), or --rule applied to it")
    a = ap.parse_args()
    t0 = time.time()
    e, space, X, W = load_element(a.element)
    if a.space and a.rule:  # F26: the rule applied to the spaceopt space (dd Lagrange gradients)
        from stiffness_family import Scorer
        from stiffness_verify import load_rule
        _, Xq, Wq = load_rule(a.rule)
        Sl = Scorer(a.element, (2.0, 3.0), (2.0,), None, None, a.space).stiffness(Xq, Wq)
        Sl = 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))
        e = dict(e, name=e["name"] + "+" + os.path.basename(a.space).replace(".json", ""))
    elif a.space:
        from space_hp import reference_sl
        Sl = reference_sl(X, a.space)
        e = dict(e, name=e["name"] + "+" + os.path.basename(a.space).replace(".json", ""))
    else:
        Sl, _ = reference_matrices_hp(space, X, W)
    if a.rule and not a.space:
        from stiffness_verify import load_rule, quad_stiffness, lagrange_gradients_hp
        _, Xq, Wq = load_rule(a.rule)
        Sl = quad_stiffness(lagrange_gradients_hp(space, X, Xq), Wq)
    els, K, M = mesh(a.N, X, W, Sl)
    n = K.shape[0]
    mode = [int(x) for x in a.mode.split(",")]
    target = np.pi ** 2 * sum(x * x for x in mode)
    ex = np.sort([np.pi ** 2 * (i * i + j * j + k * k) for i in range(1, 12) for j in range(1, 12)
                  for k in range(1, 12)])
    m = int(np.searchsorted(ex, target * (1 + 1e-12), side="right"))
    s = 1 / np.sqrt(M)
    A = (sp.diags(s) @ K @ sp.diags(s)).tocsr()
    lam, Yv = spla.eigsh(A, k=m + 3, which="SA", ncv=max(80, 4 * m), tol=1e-14)
    o = np.argsort(lam)
    lam, Yv = lam[o], Yv[:, o]
    top = spla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
    t1 = time.time()
    Xv = s[:, None] * Yv                                 # M^-1/2 y: K x = lam M x
    Kh, Kl = kx_dd(els, Xv)
    H = gram_dd(Xv, Kh, Kl)
    mh, ml = _two_prod(M[:, None], Xv)
    G = gram_dd(Xv, mh, ml)
    ritz = eigh(H, G, eigvals_only=True)
    res = np.linalg.norm(A @ Yv[:, :m] - Yv[:, :m] * lam[:m], axis=0)
    sd = (lam[:m] - ex[:m]) / ex[:m]
    sr = (ritz[:m] - ex[:m]) / ex[:m]
    nel = 6 * a.N ** 3
    work = nel * len(W) ** 2
    r = {"element": e["name"], "rule": os.path.basename(a.rule) or "exact", "N": a.N, "dofs": n,
         "rel_error": float(np.abs(sr).max()), "rel_error_double": float(np.abs(sd).max()), "modes": m,
         "lambda_max": float(top), "work_per_step": work, "cost": float(work * np.sqrt(top)),
         "signed_refined": sr.tolist(), "signed_double": sd.tolist(),
         "ritz_minus_lanczos": (ritz[:m] - lam[:m]).tolist(), "residual": res.tolist(),
         "floor_eps_lmax_rel": float(np.finfo(float).eps * top / ex[0]),
         "time_eigsh": t1 - t0, "time_refine": time.time() - t1}
    print(json.dumps(r), flush=True)
    if a.out:
        json.dump([r], open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
