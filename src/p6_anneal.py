"""Parallel simulated-annealing walks on the solution family of a valid element, minimising the
reference lambda_max with every feasibility margin >= floor. Each walker: random tangent step,
Gauss-Newton correction, Metropolis acceptance on log lambda_max. Writes the best point found.
usage: p6_anneal.py maxmin_results.json z_start.json out.json [--walkers 12] [--steps 600] [--objective ref|bloch|score]
objective score: the F15 dispersion cost score n_cell*sqrt(Bloch lambda_max)*e(kref)^(2/p) (p6_dispersion),
with the stiffness from the float Vandermonde (matches the 40-digit one to ~1e-10 at degree 4).
objective band (F22): one element for a range of target errors. With s_j the score at kref[j] and r_j a
reference score there (--refs, e.g. the best known element at each kh), minimise (mean_j (s_j/r_j)^q)^(1/q)
(--bandq; inf = the worst ratio). e at kref[j] is guarded by its neighbour, max(e_j, e_{j-1}(k_j/k_{j-1})^(2p)),
so a sign change of the dispersion error between two listed kh cannot fake a small score at one of them.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, pickle
from multiprocessing import Pool
import numpy as np
from maxmin import setup, _G, margins, correct
from p6_lmax import stiffness_trace, lmax

_S = {}


def stiffness_tensor(space):
    """Node-independent monomial stiffness blocks S[a,b,k,l] = int d_a b_k d_b b_l (reference coords)."""
    from mlcore import simplex_integral
    basis = space.basis; n = len(basis)

    def dmono(alpha, a):
        t = []
        if alpha[a]:
            e = list(alpha); e[a] -= 1; t.append((alpha[a], tuple(e)))
        if alpha[0]:
            e = list(alpha); e[0] -= 1; t.append((-alpha[0], tuple(e)))
        return t
    cache = {}
    def integ(e):
        if e not in cache:
            cache[e] = float(simplex_integral(e, 3))
        return cache[e]
    D = [[dmono(basis[k], a + 1) for a in range(3)] for k in range(n)]
    S = np.zeros((3, 3, n, n))
    for a in range(3):
        for b in range(a, 3):
            for k in range(n):
                for l in range(n):
                    v = 0.0
                    for c1, e1 in D[k][a]:
                        for c2, e2 in D[l][b]:
                            v += c1 * c2 * integ(tuple(x + y for x, y in zip(e1, e2)))
                    S[a, b, k, l] = v / 6.0
            if b != a:
                S[b, a] = S[a, b].T
    return S


def stiffness_tensor_rule(space, rule):
    """Quadrature version of stiffness_tensor: S[a,b,k,l] = sum_q w_q d_a b_k(x_q) d_b b_l(x_q)
    (reference coords, rule weights summing to the volume 1/6). Node-independent, like the exact one."""
    from stiffness_verify import load_rule
    _, P, w = load_rule(rule)
    basis = space.basis; n = len(basis)
    G = np.zeros((3, len(w), n))
    for k, al in enumerate(basis):
        for a in range(3):
            for c, i in ((al[a + 1], a + 1), (-al[0], 0)):
                if c:
                    e = list(al); e[i] -= 1
                    G[a, :, k] += c * np.prod(P ** np.array(e), axis=1)
    return np.einsum("q,aqk,bql->abkl", w / 6.0, G, G)


def bloch(space, S3, X, W):
    from p6_spaceopt import bloch_lambda_max_lanczos
    C = np.linalg.solve(space.eval_basis(X), np.eye(len(W)))
    Sl = np.einsum("ki,abkl,lj->abij", C, S3, C, optimize=True)
    return bloch_lambda_max_lanczos(X, W, Sl)


def score(space, S3, X, W, kref):
    """log of the p6_dispersion score (n_cell * sqrt(lmax) * e^(2/p)); also returns (lmax, e).
    kref is a tuple of |k|h values; e = max_k e(k) * (k_last/k)^(2p), the error at the last k implied by
    the worst asymptotic constant, so a sign change of the error near one k cannot fake a small score."""
    from scipy.linalg import eigh
    from p6_dispersion import bloch_ops, DIRS
    C = np.linalg.solve(space.eval_basis(X), np.eye(len(W)))
    Sl = np.einsum("ki,abkl,lj->abij", C, S3, C, optimize=True)
    Sl = 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))
    A, n = bloch_ops(X, W, Sl)
    lm = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
    p = _G["spec"]["p"]
    e = max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k ** 2) / k ** 2
            * (kref[-1] / k) ** (2 * p) for k in kref for d in DIRS)
    return np.log(n) + 0.5 * np.log(lm) + (2 / p) * np.log(e), lm, e


def band_scores(n, lm, errs, kref, p):
    """Guarded per-kh scores n*sqrt(lm)*e_j^(2/p), e_j = max(e(k_j), e(k_{j-1})*(k_j/k_{j-1})^(2p))."""
    g = [errs[0]] + [max(errs[j], errs[j - 1] * (kref[j] / kref[j - 1]) ** (2 * p)) for j in range(1, len(kref))]
    return np.array([n * np.sqrt(lm) * x ** (2 / p) for x in g])


def band(space, S3, X, W, kref, refs, q):
    """log of the band objective; also returns (lmax, per-kh scores)."""
    from scipy.linalg import eigh
    from p6_dispersion import bloch_ops, DIRS
    C = np.linalg.solve(space.eval_basis(X), np.eye(len(W)))
    Sl = np.einsum("ki,abkl,lj->abij", C, S3, C, optimize=True)
    Sl = 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))
    A, n = bloch_ops(X, W, Sl)
    lm = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
    errs = [max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k ** 2) / k ** 2 for d in DIRS)
            for k in kref]
    s = band_scores(n, lm, errs, kref, _G["spec"]["p"])
    r = s / np.asarray(refs)
    val = r.max() if np.isinf(q) else np.mean(r ** q) ** (1 / q)
    return np.log(val), lm, s


def init(spec, objective="ref", s3file=None, kref=(3.0,), refs=None, q=np.inf):
    setup(spec)
    _G["spec"] = spec
    _S["obj"] = objective; _S["kref"] = kref; _S["refs"] = refs; _S["q"] = q
    if objective in ("bloch", "score", "band"):
        _S["S3"] = pickle.load(open(s3file, "rb"))
    else:
        _S["S"] = stiffness_trace(_G["space"])


def walk(args):
    seed, z0, steps, floor, T0, sig0 = args
    prob, space = _G["prob"], _G["space"]
    rng = np.random.default_rng(seed)

    def f(z):
        if margins(prob, z)[0].min() < floor:
            return np.inf
        X, W = prob.nodes(z)
        if _S["obj"] == "bloch":
            return np.log(bloch(space, _S["S3"], X, W))
        if _S["obj"] == "score":
            return score(space, _S["S3"], X, W, _S["kref"])[0]
        if _S["obj"] == "band":
            return band(space, _S["S3"], X, W, _S["kref"], _S["refs"], _S["q"])[0]
        return np.log(lmax(space, _S["S"], X, W))
    z = np.array(z0); fz = f(z); best = (fz, z.copy()); sig = sig0; acc = 0
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-3
        _, J = prob.residual_jac(z)
        _, s, Vt = np.linalg.svd(J)
        N = Vt[int((s > s[0] * 1e-12).sum()):].T
        y = rng.standard_normal(N.shape[1])
        zn, ok = correct(prob, z + sig * N @ (y / np.linalg.norm(y)))
        if not ok:
            sig *= 0.8; continue
        fn = f(zn)
        if np.isfinite(fn) and (fn < fz or rng.random() < np.exp(-(fn - fz) / T)):
            z, fz = zn, fn; acc += 1; sig = min(sig * 1.2, 0.3)
            if fz < best[0]:
                best = (fz, z.copy())
        else:
            sig = max(sig * 0.9, 1e-4)
    return float(np.exp(best[0])), list(map(float, best[1])), seed, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("zfile"); ap.add_argument("out")
    ap.add_argument("--floor", type=float, default=0.005)
    ap.add_argument("--walkers", type=int, default=12)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--T0", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--rule", default="", help="stiffness quadrature rule JSON (bloch/score objectives); default exact")
    ap.add_argument("--workers", type=int, default=0, help="pool size (default: one per walker)")
    ap.add_argument("--kref", default="3", help="score objective: comma list of |k|h for the dispersion error")
    ap.add_argument("--refs", default="", help="band objective: reference score at each kref (comma list)")
    ap.add_argument("--bandq", type=float, default=np.inf, help="band objective: power mean of the ratios (inf = max)")
    ap.add_argument("--objective", choices=["ref", "bloch", "score", "band"], default="ref",
                    help="ref: reference-element lambda_max; bloch: periodic-mesh Bloch lambda_max*h^2 (what the time step sees)")
    a = ap.parse_args()
    a.kref = tuple(float(k) for k in a.kref.split(","))
    a.refs = tuple(float(r) for r in a.refs.split(",")) if a.refs else None
    if a.objective == "band" and (a.refs is None or len(a.refs) != len(a.kref)):
        ap.error("--objective band needs --refs with one value per --kref")
    data = json.load(open(a.src))
    s3file = None
    if a.objective in ("bloch", "score", "band"):
        setup(data["spec"])
        s3file = os.path.join(os.path.dirname(os.path.abspath(a.out)), "scratch",
                              "S3_" + os.path.basename(a.src).replace(".json", ".pkl"))
        if a.rule:
            s3file = s3file.replace(".pkl", "_" + os.path.basename(a.rule).replace(".json", ".pkl"))
        if not os.path.exists(s3file):
            S3 = stiffness_tensor_rule(_G["space"], a.rule) if a.rule else stiffness_tensor(_G["space"])
            pickle.dump(S3, open(s3file, "wb"))
    z0 = json.load(open(a.zfile))
    if isinstance(z0, dict):
        z0 = z0["z"]
    jobs = [(1000 + i, z0, a.steps, a.floor, a.T0, a.sigma) for i in range(a.walkers)]
    with Pool(a.workers or a.walkers, initializer=init,
              initargs=(data["spec"], a.objective, s3file, a.kref, a.refs, a.bandq)) as pool:
        res = sorted(pool.map(walk, jobs))
    key = {"score": "best_score", "band": "best_band"}.get(a.objective, "best_lmax")
    for r in res:
        print(f"walker {r[2]}: {key} {r[0]:.6g} (accepted {r[3]})")
    out = {key: res[0][0], "z": res[0][1], "all": [[r[0], r[2]] for r in res], "floor": a.floor,
           "objective": a.objective, "rule": a.rule}
    if a.objective == "score":
        init(data["spec"], "score", s3file, a.kref)
        X, W = _G["prob"].nodes(np.array(res[0][1]))
        _, lm, e = score(_G["space"], _S["S3"], X, W, a.kref)
        out.update({"kref": list(a.kref), "bloch_lambda_max": float(lm), "dispersion_error": float(e)})
    if a.objective == "band":
        init(data["spec"], "band", s3file, a.kref, a.refs, a.bandq)
        X, W = _G["prob"].nodes(np.array(res[0][1]))
        _, lm, sc = band(_G["space"], _S["S3"], X, W, a.kref, a.refs, a.bandq)
        out.update({"kref": list(a.kref), "refs": list(a.refs), "bandq": a.bandq if np.isfinite(a.bandq) else "inf", "bloch_lambda_max": float(lm),
                    "scores": list(map(float, sc)), "ratios": list(map(float, sc / np.array(a.refs)))})
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
