"""Dispersion score of an element whose space comes from spaceopt.py (float stiffness).

usage (from src/): spaceopt_score.py ELEMENT.json [SPACEFILE.json ...] [--ks 1.5,2,3]
With no space file, the element's own space is scored with the 40-digit exact stiffness. Spaces from
spaceopt.py use the float monomial stiffness (agrees with the 40-digit one to ~2e-11 relative; e(kh)
noise ~5e-11, so e(1.5) is good to ~10% at degree 5 and e(2), e(3) to <1%). fem_test.reference_matrices
is not used: its row sums are ~5e-7 at degree 5, which swamps e(kh).
Score at each kh: unknowns_per_cell * sqrt(Bloch lambda_max) * e(kh)^(2/p), as in hp_score.py.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import numpy as np
from scipy.linalg import eigh

from fem_test import load_element, reference_matrices_hp
from p6_dispersion import bloch_ops, DIRS
from spaceopt import stiffness_monomials

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch")


def space_stiffness(X, U, mons):
    D = sum(mons[0])
    MX = np.prod(X[:, None, :] ** np.array(mons, dtype=float)[None], axis=2)
    Phi = np.linalg.solve(MX @ U.T, np.eye(U.shape[0])).T @ U
    S = stiffness_monomials(mons, os.path.join(CACHE, f"stiff_mon_D{D}.npy"))
    return np.einsum("ik,abkl,jl->abij", Phi, S, Phi, optimize=True)


def score(X, W, Sl, p, ks):
    A, n = bloch_ops(X, W, Sl)
    lm = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
    errs = {k: max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k * k) / (k * k)
                   for d in DIRS) for k in ks}
    return {"unknowns_per_cell": n, "bloch_lambda_max": float(lm),
            "dispersion_error": {str(k): float(v) for k, v in errs.items()},
            "score": {str(k): float(n * np.sqrt(lm) * v ** (2 / p)) for k, v in errs.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("spaces", nargs="*")
    ap.add_argument("--ks", default="1.5,2,3")
    ap.add_argument("--out")
    a = ap.parse_args()
    ks = [float(k) for k in a.ks.split(",")]
    e, space, X, W = load_element(a.element)
    p = e["degree"]
    res = []
    if not a.spaces:
        Sl = np.array(reference_matrices_hp(space, X, W)[0], dtype=float)
        r = {"space": "original", **score(X, W, Sl, p, ks)}
        res.append(r)
    for f in a.spaces:
        sp = json.load(open(f))
        Sl = space_stiffness(X, np.array(sp["space_rows_homog_D"]), [tuple(m) for m in sp["monomials"]])
        res.append({"space": os.path.basename(f), **score(X, W, Sl, p, ks)})
    for r in res:
        print(r["space"], f"lambda_max {r['bloch_lambda_max']:.5g}",
              " ".join(f"e({k})={v:.3e}" for k, v in r["dispersion_error"].items()),
              " ".join(f"s({k})={v:.4g}" for k, v in r["score"].items()), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
