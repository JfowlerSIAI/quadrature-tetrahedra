"""Spaceopt parameters that reproduce an element's own space (a warm start for --init).

Lift corrections are set to 0 (the original edge/face generators). Each interior irrep slot gets the
admissible bubble that lies in the original space: the null space of (I - P_U0) A^T over the slot's
admissible rows A, where U0 is the own space homogenized to the setup's degree D. The own space is taken
from a bubble-only Setup at kmax = p3 - 4, where exactness pins the bubbles (checked: two random choices
must agree).

usage (from src/): spaceopt_seed.py ELEMENT.json --kmax K [--face-moves] --out SEED.json
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
from math import factorial
import numpy as np
from spaceopt import Setup


def homogenize(U, mons_lo, mons_hi):
    """Rows over degree-d monomials times (x0+x1+x2+x3)^(D-d), expressed over the degree-D monomials."""
    d, D = sum(mons_lo[0]), sum(mons_hi[0])
    idx = {tuple(m): i for i, m in enumerate(mons_hi)}
    e = D - d
    mult = [(a, b, c, e - a - b - c) for a in range(e + 1) for b in range(e + 1 - a) for c in range(e + 1 - a - b)]
    T = np.zeros((len(mons_lo), len(mons_hi)))
    for i, m in enumerate(mons_lo):
        for q in mult:
            coef = factorial(e) / np.prod([factorial(x) for x in q])
            T[i, idx[tuple(x + y for x, y in zip(m, q))]] += coef
    return U @ T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--kmax", type=int, required=True)
    ap.add_argument("--face-moves", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch")
    el = json.load(open(a.element))
    p3 = int(el["space"].strip("U()").split(",")[-1])
    st0 = Setup(a.element, p3 - 4, cache)
    rng = np.random.default_rng(0)
    U0a = st0.space_rows(rng.standard_normal(st0.nparams))
    U0b = st0.space_rows(rng.standard_normal(st0.nparams))
    s = np.linalg.svd(np.vstack([U0a, U0b]), compute_uv=False)
    assert int((s > 1e-9 * s[0]).sum()) == st0.n, "bubbles not pinned at kmax = p3 - 4"
    st = Setup(a.element, a.kmax, cache, face_moves=a.face_moves)
    U0 = homogenize(U0a, st0.mons, st.mons)
    Q, _ = np.linalg.qr(U0.T)  # (nm, n) orthonormal basis of U0
    nfree = st.Nlift.shape[1]
    y = [np.zeros(nfree)]
    seen = {}
    for kind, name, v, A, off in st.slots:
        if kind != "irrep":
            continue
        r = name.split("#")[0]
        R = A.T - Q @ (Q.T @ A.T)  # residual of each admissible row outside U0
        u, sv, vt = np.linalg.svd(R, full_matrices=True)
        # A's rows are orthonormal, so the threshold is absolute: relative to sv[0] it failed when every admissible
        # row lies in U0 (sv all ~1e-14, ML5n129q at kmax 5, F25)
        rk = int((sv > 1e-8).sum())
        N = vt[rk:]
        i = seen.get(r, 0)
        seen[r] = i + 1
        assert N.shape[0] > i, f"{name}: only {N.shape[0]} admissible bubbles in the own space"
        y.append(N[i])
    y = np.concatenate(y)
    assert len(y) == st.nparams
    U = st.space_rows(y)
    s = np.linalg.svd(np.vstack([U, U0]), compute_uv=False)
    same = int((s > 1e-8 * s[0]).sum()) == st.n
    val, why = st.evaluate(y)
    print(f"seed: dim {U.shape[0]}, same as own space: {same}, bloch lambda_max*h^2 {val:.6g} {why}")
    assert same
    json.dump({"element": a.element, "kmax": a.kmax, "D": st.D, "objective": "seed (own space)",
               "lambda_max_h2_N1": float(val), "params": y.tolist(), "space_rows_homog_D": U.tolist(),
               "monomials": [list(m) for m in st.mons]}, open(a.out, "w"))


if __name__ == "__main__":
    main()
