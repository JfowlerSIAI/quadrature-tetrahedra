"""Space optimization (F9 method, src/spaceopt.py) for a large element, warm-started at the element's
own space, by finite-difference gradient descent.

With --kmax equal to the interior bubble degree of the element's space (8 for U(6,6,9,12)), the
bubble pool b*P_kmax has exactly as many dimensions as there are interior nodes, so any generic
irrep choice spans the original interior space; only the face-lift corrections are free. Lift
parameters = 0 is then the original space, and descent can only improve on it.

Why not spaceopt's evolution strategy: with 574 parameters its comma selection drifted away from the
start without finding a better point in 20 generations. Each evaluation here costs ~0.5 s
(single-threaded BLAS per worker, Lanczos for the top Bloch eigenvalue), so a forward-difference
gradient over all lift parameters costs ~30 s on 10 workers. Each step: gradient, then a parallel
line search over several step lengths along -g/|g|.

The Setup is built once and pickled for the workers.
usage: p6_spaceopt.py element.json --kmax 8 --out results/spaceopt_....json [--steps 100]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, pickle, time
from multiprocessing import Pool
import numpy as np
from scipy.sparse.linalg import eigsh

import spaceopt
from spaceopt import Setup
from fem_test import kuhn_mesh


def bloch_lambda_max_lanczos(X, W, Sl, thetas=None):
    """fem_test.bloch_lambda_max with the top eigenvalue from Lanczos (same value, ~8x faster)."""
    if thetas is None:
        thetas = [np.array(t) * np.pi for t in np.ndindex(2, 2, 2)]
    tets = kuhn_mesh(1)
    keys, dofs, shifts = {}, [], []
    for T in tets:
        P = X @ T
        canon = np.mod(np.round(P, 12), 1.0)
        sh = np.round(P - canon).astype(int)
        d = []
        for c in canon:
            k = tuple(np.round(c * 1e8).astype(np.int64))
            if k not in keys:
                keys[k] = len(keys)
            d.append(keys[k])
        dofs.append(np.array(d))
        shifts.append(sh)
    n = len(keys)
    M = np.zeros(n)
    Kes = []
    for T, d in zip(tets, dofs):
        B = (T[1:] - T[0]).T
        detB = abs(np.linalg.det(B))
        Bi = np.linalg.inv(B)
        Kes.append(detB * np.einsum("ab,abij->ij", Bi @ Bi.T, Sl))
        np.add.at(M, d, detB / 6.0 * W)
    s = 1 / np.sqrt(M)
    best = 0.0
    for th in thetas:
        K = np.zeros((n, n), dtype=complex)
        for Ke, d, sh in zip(Kes, dofs, shifts):
            ph = np.exp(1j * (sh @ th))
            np.add.at(K, (d[:, None], d[None, :]), np.conj(ph)[:, None] * Ke * ph[None, :])  # see fem_test
        A = K * s[:, None] * s[None, :]
        best = max(best, float(eigsh(A, k=1, which="LA", tol=1e-12, return_eigenvectors=False)[0]))
    return best


spaceopt.bloch_lambda_max = bloch_lambda_max_lanczos

_W = {}


def winit(pkl, irr):
    spaceopt.bloch_lambda_max = bloch_lambda_max_lanczos
    _W["st"] = pickle.load(open(pkl, "rb"))
    _W["irr"] = np.asarray(irr)


def wobj(y):
    try:
        v, _ = _W["st"].evaluate(np.concatenate([np.asarray(y), _W["irr"]]))
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return 1e3
    return float(np.log(v)) if np.isfinite(v) and v > 0 else 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--h", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=str, help="resume from the lift params of an earlier --out/.ckpt file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch")
    pkl = os.path.join(cache, f"setup_{os.path.basename(a.element)}_k{a.kmax}.pkl")
    if os.path.exists(pkl):
        st = pickle.load(open(pkl, "rb"))
    else:
        st = Setup(a.element, a.kmax, cache)
        pickle.dump(st, open(pkl, "wb"))
    k = st.Nlift.shape[1]
    irr = rng.standard_normal(st.nparams - k)
    _W["st"], _W["irr"] = st, irr
    x = np.zeros(k)
    if a.init:
        x = np.array(json.load(open(a.init))["lift_params"])
    f0 = wobj(np.zeros(k))
    fx = wobj(x)
    print(f"setup {time.time() - t0:.0f}s: n={st.n}, lift parameters {k}; original space "
          f"lambda_max*h^2 {np.exp(f0):.6g}; start {np.exp(fx):.6g}", flush=True)
    lengths = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4]

    def save(path, x, fx):
        y = np.concatenate([x, irr])
        out = {"element": a.element, "kmax": a.kmax, "D": st.D, "lambda_max_h2_N1": float(np.exp(fx)),
               "lambda_max_h2_original": float(np.exp(f0)), "lift_params": list(map(float, x)),
               "params": list(map(float, y))}
        if path == a.out:
            out["space_rows_homog_D"] = st.space_rows(y).tolist()
            out["monomials"] = st.mons
        json.dump(out, open(path, "w"))

    with Pool(a.workers, initializer=winit, initargs=(pkl, list(irr))) as pool:
        for it in range(a.steps):
            E = np.eye(k) * a.h
            fp = np.array(pool.map(wobj, [list(x + e) for e in E]))
            g = (fp - fx) / a.h
            g[~np.isfinite(g) | (np.abs(fp) >= 1e3)] = 0.0
            gn = np.linalg.norm(g)
            if gn == 0:
                break
            d = -g / gn
            fl = np.array(pool.map(wobj, [list(x + L * d) for L in lengths]))
            j = int(np.argmin(fl))
            print(f"step {it}: lambda_max*h^2 {np.exp(fx):.6g} -> {np.exp(fl[j]):.6g} (|g| {gn:.3g}, "
                  f"length {lengths[j]:g}) {time.time() - t0:.0f}s", flush=True)
            if fl[j] >= fx:
                break
            x, fx = x + lengths[j] * d, fl[j]
            save(a.out + ".ckpt", x, fx)
    save(a.out, x, fx)
    print(f"best lambda_max*h^2 (N=1 Bloch) {np.exp(fx):.6g} (original {np.exp(f0):.6g})", flush=True)


if __name__ == "__main__":
    main()
