"""Asymptotic cost score of a mass-lumped element from its periodic Bloch spectrum.

For each element: the Bloch lambda_max*h^2 (top of M^-1 K over theta in {0,pi}^3 on the periodic
N=1 Kuhn mesh), the dispersion error e(k) = |lambda_1(theta=k*dir) - k^2| / k^2 of the lowest
Bloch eigenvalue at |k| h = k (max over 4 directions), and the periodic unknowns per mesh cell.
With error ~ C (kh)^(2p) at fixed accuracy, cost ~ unknowns_per_cell * sqrt(lambda_max) * C^(4/(2p));
the score uses C ~ e(kref). It reproduces the measured cost ranking of ML6n298/283/238.

The stiffness must be high precision (fem_test.reference_matrices_hp): the float Vandermonde
inverse leaves Sl asymmetric at ~1e-4, which swamps the small eigenvalues.
usage: p6_dispersion.py element.json [element2.json ...] [--k 2,3] [--kref 3]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
import numpy as np
from scipy.linalg import eigh
from fem_test import load_element, reference_matrices_hp, kuhn_mesh

DIRS = [np.array([1, 0, 0.]), np.array([1, 1, 0.]) / np.sqrt(2), np.array([1, 1, 1.]) / np.sqrt(3),
        np.array([.3, .5, .81]) / np.linalg.norm([.3, .5, .81])]


def bloch_ops(X, W, Sl):
    tets = kuhn_mesh(1)
    keys, dofs, shifts = {}, [], []
    for T in tets:
        P = X @ T
        canon = np.mod(np.round(P, 12), 1.0)
        sh = np.round(P - canon).astype(int)
        d = []
        for c in canon:
            k = tuple(np.round(c * 1e8).astype(np.int64))
            keys.setdefault(k, len(keys))
            d.append(keys[k])
        dofs.append(np.array(d)); shifts.append(sh)
    n = len(keys)
    M = np.zeros(n); Kes = []
    for T, d in zip(tets, dofs):
        B = (T[1:] - T[0]).T
        detB = abs(np.linalg.det(B)); Bi = np.linalg.inv(B)
        Kes.append(detB * np.einsum("ab,abij->ij", Bi @ Bi.T, Sl))
        np.add.at(M, d, detB / 6.0 * W)
    s = 1 / np.sqrt(M)

    def A(th):
        K = np.zeros((n, n), complex)
        for Ke, d, sh in zip(Kes, dofs, shifts):
            ph = np.exp(1j * (sh @ th))
            np.add.at(K, (d[:, None], d[None, :]), np.conj(ph)[:, None] * Ke * ph[None, :])
        return K * s[:, None] * s[None, :]
    return A, n


def score(path, ks=(2.0, 3.0), kref=3.0):
    e, space, X, W = load_element(path)
    t0 = time.time()
    Sl, _ = reference_matrices_hp(space, X, W)
    A, n = bloch_ops(X, W, Sl)
    lmax = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
    errs = {}
    for k in ks:
        errs[k] = max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k * k) / (k * k)
                      for d in DIRS)
    p = e["degree"]
    out = {"element": e["name"], "nodes": len(W), "unknowns_per_cell": n, "bloch_lambda_max": float(lmax),
           "dispersion_error": {str(k): float(v) for k, v in errs.items()},
           "score": float(n * np.sqrt(lmax) * errs[kref] ** (4 / (2 * p))), "seconds": time.time() - t0}
    if len(ks) > 1:
        k1, k2 = ks[-2], ks[-1]
        out["dispersion_rate"] = float(np.log(errs[k2] / errs[k1]) / np.log(k2 / k1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("elements", nargs="+")
    ap.add_argument("--k", default="2,3")
    ap.add_argument("--kref", type=float, default=3.0)
    a = ap.parse_args()
    ks = tuple(float(x) for x in a.k.split(","))
    for path in a.elements:
        print(json.dumps(score(path, ks, a.kref)), flush=True)


if __name__ == "__main__":
    main()
