"""Search for symmetric stiffness quadrature rules (Geevers et al. 2019, C6-C8).

For an element, build the C8 invariant equations (exact on P_{p-1} x DU), enumerate
interior orbit configurations (K4, K31, K22, K211, K1111) with #parameters >= #equations
in order of increasing point count, and run the mlsearch Levenberg-Marquardt solver from
random starts. A solution is accepted if the residual is tiny, all weights are positive,
all points are strictly inside and distinct (C6), and the rule is spurious-free (C7).

  python src/stiffness_search.py ML4n72 --max-points 60 --starts 2000 --workers 20 --out results/stiff_ML4n72.json
  python src/stiffness_search.py ML4n72 --full    # full degree-D equations instead of C8
"""

import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import EquationSystem, orbit_types, monomials, partition_of, Fraction
from mlsearch import Problem, FastProblem, lm, VarPro, full_from_varpro, POLISH_GATE
import stiffness_rule as sr

INTERIOR = ["C", "I4", "I6", "I12", "I24", "R12"]  # Geevers types [4], [3,1], [2,2], [2,1,1], [1,1,1,1];
# R12 (F29): chiral 12-point orbit of a rotation-only rule (stiffness_chiral.py). Configurations (5-tuples) never use it.
NPAR = {"C": 1, "I4": 2, "I6": 2, "I12": 3, "I24": 4, "R12": 4}
SIZE = {"C": 1, "I4": 4, "I6": 6, "I12": 12, "I24": 24, "R12": 12}
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch")


def equations(name, full=False):
    """(D, rows) for the element's C8 system (cached), or the full degree-D system."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"stiff_c8_{name}{'_full' if full else ''}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    p, sp = sr.element_space(name)
    D, rows = sr.c8_equations(sp, p)
    if full:
        rows = [{lam: Fraction(1)} for lam in sorted({partition_of(e) for e in monomials(D, 4)})]
    pickle.dump((D, rows), open(f, "wb"))
    return D, rows


def configurations(neq, min_points, max_points, extra=2):
    """All (K4, K31, K22, K211, K1111) with neq <= params <= neq + extra, sorted by points."""
    out = []
    for k1111 in range(0, max_points // 24 + 1):
        for k211 in range(0, (max_points - 24 * k1111) // 12 + 1):
            for k22 in range(0, (max_points - 24 * k1111 - 12 * k211) // 6 + 1):
                for k31 in range(0, (max_points - 24 * k1111 - 12 * k211 - 6 * k22) // 4 + 1):
                    for k4 in (0, 1):
                        K = (k4, k31, k22, k211, k1111)
                        npts = sum(k * SIZE[n] for k, n in zip(K, INTERIOR))
                        npar = sum(k * NPAR[n] for k, n in zip(K, INTERIOR))
                        if min_points <= npts <= max_points and neq <= npar <= neq + extra:
                            out.append((npts, npar, K))
    out.sort()
    return out


_G = {}


def _init(D, rows):
    _G["eqs"] = EquationSystem(3, D, rows)
    _G["ot"] = {o.name: o for o in orbit_types(3)}


def _orbits(K):
    return [_G["ot"][n] for k, n in zip(K, INTERIOR) for _ in range(k)]


def _run(task):
    """Random starts for one configuration; returns candidate exact solutions."""
    K, seed, starts, iters = task
    rng = np.random.default_rng(seed)
    prob = Problem(_G["eqs"], _orbits(K))
    fast = FastProblem(prob) if FastProblem is not None else None
    sols, best, reasons = [], np.inf, {}
    for s in range(starts):
        z0 = prob.random_start(rng)
        if fast is not None:
            t, fvp = fast.lm_varpro(z0[:prob.np], iters)
        else:
            t, fvp = lm(VarPro(prob), z0[:prob.np], iters=iters)
        if not np.isfinite(fvp) or fvp > POLISH_GATE:
            best = min(best, fvp) if np.isfinite(fvp) else best
            continue
        if fast is not None:
            z, f = fast.lm_full(np.concatenate([t, fast.varpro_weights(t)]), 100)
        else:
            z, f = lm(prob, full_from_varpro(prob, t), iters=100)
        best = min(best, f)
        if f > 1e-24:
            continue
        ok, why = prob.valid(z)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        ts, w = prob.split(z)
        sols.append({"K": K, "residual2": float(f), "params": [list(map(float, t)) for t in ts],
                     "weights": list(map(float, w)), "seed": seed, "start": s})
    return K, sols, float(best), reasons


# ---------------------------------------------------------------- C7

def rule_points(K, params, weights):
    from stiffness_chiral import rule_orbit_types
    ot = rule_orbit_types()
    X, W = [], []
    for o, t, w in zip([ot[n] for k, n in zip(K, INTERIOR) for _ in range(k)], params, weights):
        pts = o.points(np.array(t))
        X.append(pts)
        W.extend([w] * len(pts))
    return np.vstack(X), np.array(W)


def gradient_matrix(space, X):
    """Rows: d/dxi_a (a = 1,2,3; xi_a = l_a) of every basis monomial at every point;
    columns: basis functions. d/dxi_a = d/dl_a - d/dl_0."""
    B = np.array(space.basis, dtype=float)
    rows = []
    for a in (1, 2, 3):
        Ga = np.zeros((len(X), len(B)))
        for i, j, s in ((a, a, 1.0), (0, 0, -1.0)):
            E = B.copy()
            coef = E[:, i].copy()
            E[:, i] = np.maximum(E[:, i] - 1, 0)
            Ga += s * coef[None, :] * np.prod(X[:, None, :] ** E[None, :, :], axis=2)
        rows.append(Ga)
    return np.vstack(rows)


def spurious_free(space, X):
    """C7: the gradient matrix has a one-dimensional null space (the constants).
    Returns (ok, sigma_{n-1}/sigma_1, sigma_n/sigma_1) of a column-scaled matrix."""
    if hasattr(space, "U"):  # stiffness_space.FloatSpace: gradients of its rows
        from stiffness_space import gradient_matrix as gm_space
        G = gm_space(space, X)
    else:
        G = gradient_matrix(space, X)
    G = G / np.maximum(np.linalg.norm(G, axis=0), 1e-300)
    s = np.linalg.svd(G, compute_uv=False)
    if len(s) < space.dim:
        return False, 0.0, 0.0
    r2, r1 = s[space.dim - 2] / s[0], s[space.dim - 1] / s[0]
    return bool(r2 > 1e3 * max(r1, 1e-14) and r2 > 1e-10), float(r2), float(r1)


def canonical(K, params, weights):
    """Orbit-order and parametrization independent key: sorted (sorted rep, weight) rows."""
    ot = {o.name: o for o in orbit_types(3)}
    rows = []
    for o, t, w in zip([ot[n] for k, n in zip(K, INTERIOR) for _ in range(k)], params, weights):
        rows.append(tuple(sorted(o.rep(np.array(t)))) + (w,))
    return np.array(sorted(rows))


def dedupe(sols, tol=1e-7):
    out = []
    for s in sols:
        key = (tuple(s["K"]), canonical(s["K"], s["params"], s["weights"]))
        if not any(k[0] == key[0] and np.allclose(k[1], key[1], atol=tol) for k, _ in out):
            out.append((key, s))
    return [s for _, s in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--full", action="store_true", help="full degree-D exactness instead of C8")
    ap.add_argument("--min-points", type=int, default=1)
    ap.add_argument("--max-points", type=int, required=True)
    ap.add_argument("--extra", type=int, default=2, help="allow params up to neq + extra")
    ap.add_argument("--starts", type=int, default=1000, help="random starts per chunk")
    ap.add_argument("--chunks", type=int, default=20, help="chunks per configuration")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--stop-after", type=int, default=1,
                    help="stop after this many point counts with an accepted rule")
    ap.add_argument("--only", default="", help="comma list of configs 'a.b.c.d.e' to run")
    ap.add_argument("--space", default="", help="F26: spaceopt.py output (element is then an element JSON)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.space:  # F26: element is an element JSON, the rule is for the spaceopt space (its C8)
        from stiffness_space import FloatSpace, equations as space_equations
        from fem_test import load_element
        space = FloatSpace(a.space)
        D, rows = space_equations(space, load_element(a.element)[0]["degree"])
    else:
        D, rows = equations(a.element, a.full)
        _, space = sr.element_space(a.element)
    neq = len(rows)
    cfgs = configurations(neq, a.min_points, a.max_points, a.extra)
    if a.only:
        want = {tuple(int(x) for x in s.split(".")) for s in a.only.split(",")}
        cfgs = [c for c in cfgs if c[2] in want]
    print(f"{a.element}: D {D}, {neq} equations, {len(cfgs)} configurations "
          f"({cfgs[0][0] if cfgs else '-'}..{cfgs[-1][0] if cfgs else '-'} points)", flush=True)
    log = {"element": a.element, "D": D, "neq": neq, "full": a.full, "configs": [], "rules": []}
    found_counts = set()
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(D, rows)) as pool:
        for npts, npar, K in cfgs:
            if len(found_counts) >= a.stop_after and npts > max(found_counts):
                break
            tasks = [(K, 1000 * c + 7, a.starts, a.iters) for c in range(a.chunks)]
            sols, best, reasons = [], np.inf, {}
            for _, s, b, r in pool.imap_unordered(_run, tasks):
                sols += s
                best = min(best, b)
                for k, v in r.items():
                    reasons[k] = reasons.get(k, 0) + v
            sols = dedupe(sols)
            acc = []
            for s in sols:
                X, W = rule_points(K, s["params"], s["weights"])
                ok, r2, r1 = spurious_free(space, X)
                s.update({"npts": npts, "c7": ok, "c7_sigma": [r2, r1], "min_weight_x_n": float(min(s["weights"]) * npts)})
                if ok:
                    acc.append(s)
            print(f"  {npts:4d} pts {npar:3d} par K={K}: exact valid {len(sols)}, C7 ok {len(acc)}, "
                  f"best res2 {best:.1e}, rejected {reasons}  [{time.time() - t0:.0f}s]", flush=True)
            log["configs"].append({"npts": npts, "npar": npar, "K": K, "valid": len(sols), "accepted": len(acc),
                                   "best_res2": best, "rejected": reasons})
            log["rules"] += sols
            if acc:
                found_counts.add(npts)
            json.dump(log, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
