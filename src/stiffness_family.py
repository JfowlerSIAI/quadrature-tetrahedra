"""Optimize a stiffness quadrature rule along its C8 solution family for the dispersion score.

A symmetric rule with more parameters than C8 equations lies on a solution family of dimension
slack = params - equations. This tool
  trace   walks a one-parameter family (slack 1) in both directions by predictor-corrector
          (tangent = null vector of the C8 Jacobian, Gauss-Newton min-norm correction) until a
          weight reaches zero, a point leaves the tetrahedron or two points meet, and scores
          every step;
  opt     minimizes the score over a family of any dimension by compass search in the tangent
          space (each trial point corrected back onto the family), several directions in parallel.
The score is the F15/F19 cost score n_cell * sqrt(Bloch lambda_max) * e^(2/p), with the guarded
e = max_k e(k) * (k_last/k)^(2p) over --kref. With --refs (F22) the score is instead the band objective of
p6_anneal.py: the worst ratio of the neighbour-guarded score at each --kref to the reference score there.

Stiffness: the Lagrange coefficients C = V^-1 of the element are computed once in 40-digit
arithmetic and kept as a float hi + lo pair; for each rule the monomial gradients at the points are
evaluated in float and multiplied by hi and lo. `check` compares this with the all-40-digit
stiffness of stiffness_verify.py.

  python src/stiffness_family.py trace results/elements/ML4n72.json results/stiffness/ML4n72-stiffness-q55.json \
      --element ML4n72 --kref 2,3 --out results/stiffness/fam/ML4n72_q55_trace.json
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import pickle
import sys
import time
from decimal import Decimal, getcontext
from multiprocessing import Pool
import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import EquationSystem
from fem_test import load_element, bary_decimal
from p6_dispersion import bloch_ops, DIRS
from stiffness_search import equations, gradient_matrix, spurious_free, rule_points, INTERIOR, NPAR
from stiffness_elim import to_problem, from_z
from stiffness_verify import load_rule, quad_stiffness

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# ---------------------------------------------------------------- stiffness and score

def lagrange_coeffs_hp(space, X, digits=40):
    """C (n, n) with phi_j = sum_k C[k, j] b_k, by 40-digit Gauss-Jordan; returned as float hi, lo."""
    getcontext().prec = digits
    basis = space.basis
    n = len(basis)
    Xd = bary_decimal(X)

    def mono(x, e):
        r = Decimal(1)
        for i in range(4):
            if e[i]:
                r *= x[i] ** e[i]
        return r

    M = [[mono(x, a) for a in basis] + [Decimal(int(i == j)) for j in range(n)] for i, x in enumerate(Xd)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        inv = 1 / M[c][c]
        M[c] = [v * inv for v in M[c]]
        Mc = M[c]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [vr - f * vc for vr, vc in zip(M[r], Mc)]
    hi = np.array([[float(v) for v in row[n:]] for row in M])
    lo = np.array([[float(v - Decimal(float(v))) for v in row[n:]] for row in M])  # Decimal(float) is exact; repr() is not
    return hi, lo


# double-double arithmetic (Dekker / Knuth error-free transformations), vectorized

def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _split(a):
    c = 134217729.0 * a
    h = c - (c - a)
    return h, a - h


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_mul(ah, al, bh, bl):
    p, e = _two_prod(ah, bh)
    e = e + (ah * bl + al * bh)
    s = p + e
    return s, e - (s - p)


def _dd_add(ah, al, bh, bl):
    """Accurate (not sloppy) dd addition: the G @ C sums cancel by ~1e10 at degree 6."""
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)
    e = e + t
    u = s + e
    e = e - (u - s)
    e = e + f
    v = u + e
    return v, e - (v - u)


def lagrange_gradients_dd(space, Xq, Chi, Clo, split=False):
    """(3 nq, n): d/dxi_a of the Lagrange basis at the points, rows a = 1, 2, 3 stacked
    (split: the double-double pair (hi, lo) instead of their float sum).
    Monomial gradients (points taken as exact floats) and the product with C in double-double.
    At degree 6 a plain float product loses ~5e-11 relative in the stiffness, enough to move
    e(kh=2) by 30%; this agrees with the 40-digit stiffness to ~1e-15."""
    B = np.array(space.basis)
    nq, n = len(Xq), len(B)
    maxe = int(B.max())
    # on the plane: l1..l3 exact floats, l0 = 1 - l1 - l2 - l3 in dd
    Lh = np.array(Xq.T, dtype=float)
    Ll = np.zeros_like(Lh)
    h, l = np.ones(nq), np.zeros(nq)
    for a in (1, 2, 3):
        h, l = _dd_add(h, l, -Lh[a], np.zeros(nq))
    Lh[0], Ll[0] = h, l
    # powers x_i^e in dd: P[e][i] -> (hi, lo) arrays over points
    Ph = np.ones((maxe + 1, 4, nq))
    Pl = np.zeros((maxe + 1, 4, nq))
    for e in range(1, maxe + 1):
        Ph[e], Pl[e] = _dd_mul(Ph[e - 1], Pl[e - 1], Lh, Ll)
    Gh = np.zeros((3 * nq, n))
    Gl = np.zeros((3 * nq, n))
    for a in (1, 2, 3):
        rows = slice((a - 1) * nq, a * nq)
        for i, s in ((a, 1.0), (0, -1.0)):
            for k in range(n):
                c = B[k, i]
                if c == 0:
                    continue
                E = B[k].copy()
                E[i] -= 1
                mh, ml = np.ones(nq), np.zeros(nq)
                for j in range(4):
                    if E[j]:
                        mh, ml = _dd_mul(mh, ml, Ph[E[j], j], Pl[E[j], j])
                mh, ml = _dd_mul(mh, ml, np.full(nq, s * c), np.zeros(nq))
                Gh[rows, k], Gl[rows, k] = _dd_add(Gh[rows, k], Gl[rows, k], mh, ml)
    # G @ C in dd, accumulating over k
    Rh = np.zeros((3 * nq, Chi.shape[1]))
    Rl = np.zeros((3 * nq, Chi.shape[1]))
    for k in range(n):
        ph, pl = _dd_mul(Gh[:, k:k + 1], Gl[:, k:k + 1], Chi[k:k + 1, :], Clo[k:k + 1, :])
        Rh, Rl = _dd_add(Rh, Rl, ph, pl)
    return (Rh, Rl) if split else Rh + Rl


class Scorer:
    def __init__(self, element_path, kref, ks, cache=None, refs=None, space_path=None):
        self.e, self.space, self.X, self.W = load_element(element_path)
        self.refs = tuple(refs) if refs else None
        self.p = self.e["degree"]
        self.kref, self.ks = tuple(kref), tuple(ks)
        if space_path:  # F26: a spaceopt space (stiffness_space.FloatSpace), Lagrange coefficients over its monomials
            from stiffness_space import FloatSpace, lagrange_coeffs
            self.space = FloatSpace(space_path)
            self.Chi, self.Clo = lagrange_coeffs(self.space, self.X)
        elif cache and os.path.exists(cache):
            self.Chi, self.Clo = pickle.load(open(cache, "rb"))
        else:
            self.Chi, self.Clo = lagrange_coeffs_hp(self.space, self.X)
            if cache:
                pickle.dump((self.Chi, self.Clo), open(cache, "wb"))

    def stiffness(self, Xq, Wq):
        G = lagrange_gradients_dd(self.space, Xq, self.Chi, self.Clo)
        nq = len(Xq)
        return quad_stiffness([G[a * nq:(a + 1) * nq] for a in range(3)], Wq)

    def score(self, Xq, Wq):
        Sl = self.stiffness(Xq, Wq)
        Sl = 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))
        A, n = bloch_ops(self.X, self.W, Sl)
        lm = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
        ks = sorted(set(self.ks) | set(self.kref))
        err = {k: max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k * k) / (k * k)
                      for d in DIRS) for k in ks}
        p = self.p
        eg = max(err[k] * (self.kref[-1] / k) ** (2 * p) for k in self.kref)
        if self.refs:
            from p6_anneal import band_scores
            sb = band_scores(n, lm, [err[k] for k in self.kref], self.kref, p)
            ratios = sb / np.array(self.refs)
            return {"unknowns_per_cell": n, "bloch_lambda_max": float(lm),
                    "dispersion_error": {str(k): float(v) for k, v in err.items()},
                    "band_scores": list(map(float, sb)), "ratios": list(map(float, ratios)),
                    "score": float(ratios.max())}
        return {"unknowns_per_cell": n, "bloch_lambda_max": float(lm),
                "dispersion_error": {str(k): float(v) for k, v in err.items()},
                "e_guard": float(eg), "score": float(n * np.sqrt(lm) * eg ** (2 / p)),
                "score_k": {str(k): float(n * np.sqrt(lm) * err[k] ** (2 / p)) for k in ks}}


# ---------------------------------------------------------------- family geometry

def null_basis(J):
    _, s, Vt = np.linalg.svd(J)
    rank = int(np.sum(s > 1e-10 * s[0]))
    return Vt[rank:].T


def correct(prob, z, iters=12, tol=1e-26):
    """Gauss-Newton with min-norm steps back onto the C8 variety."""
    for _ in range(iters):
        R, J = prob.residual_jac(z)
        f = R @ R
        if not np.isfinite(f):
            return z, np.inf
        if f < tol:
            # polish: extra steps to machine precision (the F23 rate scorer resolves 1e-14 consistency errors)
            for _ in range(3):
                z2 = z - np.linalg.lstsq(J, R, rcond=None)[0]
                R2, J2 = prob.residual_jac(z2)
                if not R2 @ R2 < f:
                    break
                z, R, J, f = z2, R2, J2, float(R2 @ R2)
            return z, f
        z = z - np.linalg.lstsq(J, R, rcond=None)[0]
    R, _ = prob.residual_jac(z)
    return z, float(R @ R)


def admissible(prob, z, space, check_c7=True):
    ts, w = prob.split(z)
    if np.any(w <= 0):
        return False, "weight"
    if not all(o.check(t) for o, t in zip(prob.orbits, ts)):
        return False, "position"
    X, W = prob.nodes(z)
    d = X[:, None, :] - X[None, :, :]
    dd = np.sqrt((d ** 2).sum(-1)) + np.eye(len(X))
    if dd.min() < 1e-4:
        return False, "coincident"
    if check_c7 and not spurious_free(space, X)[0]:
        return False, "C7"
    return True, ""


def trace(prob, z0, space, h0=0.01, hmax=0.03, max_steps=2000):
    """Both branches of a one-parameter family from z0. Returns [(s, z)] sorted by arclength s,
    and the end reasons (negative side, positive side)."""
    z0, f = correct(prob, z0)
    assert f < 1e-24, f"start not on the family: {f:.1e}"
    N = null_basis(prob.residual_jac(z0)[1])
    assert N.shape[1] == 1, f"family dimension {N.shape[1]}"
    pts, ends = [(0.0, z0)], []
    for sign in (-1.0, 1.0):
        z, t, s, h = z0.copy(), sign * N[:, 0], 0.0, h0
        why = "max steps"
        for _ in range(max_steps):
            zp, f = correct(prob, z + h * t)
            if f > 1e-24 or np.linalg.norm(zp - z) > 2 * h:
                h /= 2
                if h < 1e-6:
                    why = "stalled"
                    break
                continue
            ok, r = admissible(prob, zp, space, check_c7=False)
            if not ok:
                if h > 1e-5:
                    h /= 4
                    continue
                why = r
                break
            tn = null_basis(prob.residual_jac(zp)[1])[:, 0]
            t = tn if tn @ t > 0 else -tn
            s += sign * np.linalg.norm(zp - z)
            z = zp
            pts.append((s, z.copy()))
            h = min(h * 1.3, hmax)
        ends.append(why)
    pts.sort(key=lambda x: x[0])
    return pts, ends


# ---------------------------------------------------------------- parallel scoring

_W = {}


def _init(element, kref, ks, cache, D, rows, orbit_names, refs=None, rate=None, space_path=None):
    if rate:  # F23 rate objective: worst high-precision error constant over a small-kh band (bloch_hp.py)
        from bloch_hp import RateScorer
        _W["sc"] = RateScorer(element, rate[0], rate[1], cache, space_path)
    else:
        _W["sc"] = Scorer(element, kref, ks, cache, refs, space_path)
    _W["D_rows"] = (D, rows)


def _score_rule(args):
    tag, Xq, Wq = args
    t0 = time.time()
    r = _W["sc"].score(Xq, Wq)
    c7 = spurious_free(_W["sc"].space, Xq)
    r.update({"tag": tag, "c7": bool(c7[0]), "min_weight_x_n": float(Wq.min() * len(Wq)),
              "min_bary": float(Xq.min()), "seconds": round(time.time() - t0, 1)})
    return r


def rule_json(prob, z, name, element, D, neq, source):
    ts, w = prob.split(z)
    X, W = prob.nodes(z)
    orbits = [{"type": o.name, "size": o.size, "params": list(map(float, t)),
               "representative": list(map(float, o.rep(t))), "weight_volume1": float(wk)}
              for o, t, wk in zip(prob.orbits, ts, w)]
    return {"name": name, "element": element,
            "criterion": "Geevers et al. 2019 C6-C8: positive weights, spurious-free, exact on P_{p-1} x DU",
            "D": D, "invariant_equations": neq, "points": int(len(W)), "source": source,
            "orbits": orbits, "points_barycentric": X.tolist(), "weights_volume1": W.tolist()}


def add_orbits(eqs, orbits, types, wfrac, seed, tries=200):
    """F23: grow a rule's family by orbits of the given types (C, I4, I6, I12, I24) at random interior
    positions, each new point weighted wfrac x the mean weight (1 / points), then correct the whole rule back onto C8.
    A new orbit of weight 0 is an exact solution, so a small weight starts close to the variety; the
    family through the result has slack increased by the new orbits' parameter counts."""
    from mlsearch import Problem
    from mlcore import generic_params
    from stiffness_chiral import rule_orbit_types
    ot = rule_orbit_types()
    rng = np.random.default_rng(seed)
    npts = sum(ot[o[0]].size for o in orbits) + sum(ot[t].size for t in types)
    for _ in range(tries):
        new = [(t, list(map(float, generic_params(ot[t], rng))), wfrac / npts) for t in types]
        cand = orbits + new
        prob, z, _ = to_problem(eqs, cand)
        z, f = correct(prob, z, iters=30)
        if f < 1e-24 and prob.valid(z)[0]:
            return from_z(prob, z)
    raise RuntimeError(f"no valid start after adding {types}")


def setup(a):
    if getattr(a, "space", ""):
        from stiffness_space import FloatSpace, equations as space_equations
        D, rows = space_equations(FloatSpace(a.space), load_element(a.element_json)[0]["degree"])
    else:
        D, rows = equations(a.element)
    eqs = EquationSystem(3, D, rows)
    from stiffness_tables import orbit_decomposition
    _, Xr, Wr = load_rule(a.rule)
    orbits = orbit_decomposition(Xr, Wr)
    if getattr(a, "add", ""):
        orbits = add_orbits(eqs, orbits, a.add.split(","), a.add_weight, a.add_seed)
    prob, z, K = to_problem(eqs, orbits)
    import hashlib  # key the cache on the element's contents: a rewritten element file must not reuse old coefficients
    h = hashlib.sha1(open(a.element_json, "rb").read()).hexdigest()[:10]
    cache = os.path.join(ROOT, "scratch", "lagC_" + os.path.basename(a.element_json).replace(".json", f"_{h}.pkl"))
    if getattr(a, "space", ""):
        print("computing 40-digit Lagrange coefficients of the space ...", flush=True)
        Scorer(a.element_json, a.kref, a.ks, None, None, a.space)
    elif not os.path.exists(cache):
        print("computing 40-digit Lagrange coefficients ...", flush=True)
        Scorer(a.element_json, a.kref, a.ks, cache)
    return D, rows, prob, z, K, cache


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["trace", "opt", "check", "score"])
    ap.add_argument("element_json")
    ap.add_argument("rule")
    ap.add_argument("--element", required=True, help="stiffness_rule element name for the C8 system")
    ap.add_argument("--kref", default="2,3")
    ap.add_argument("--ks", default="1.5,2,3")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--h", type=float, default=0.01, help="trace: initial step")
    ap.add_argument("--hmax", type=float, default=0.03)
    ap.add_argument("--every", type=int, default=1, help="trace: score every k-th step")
    ap.add_argument("--iters", type=int, default=30, help="opt: compass iterations")
    ap.add_argument("--sigma", type=float, default=0.02, help="opt: initial step")
    ap.add_argument("--name", default="")
    ap.add_argument("--refs", default="", help="band objective: reference score per --kref (comma list)")
    ap.add_argument("--add", default="", help="F23: comma list of orbit types to add to the rule (e.g. I24,I12)")
    ap.add_argument("--add-weight", type=float, default=0.2, help="--add: weight of a new point relative to the mean")
    ap.add_argument("--add-seed", type=int, default=0)
    ap.add_argument("--rate-ks", default="", help="rate objective (bloch_hp.py): kh list, e.g. 0.75,1,1.25,1.5")
    ap.add_argument("--rate-band", default="", help="rate objective: the ks whose worst constant is scored")
    ap.add_argument("--space", default="", help="F26: spaceopt.py output; the rule is for this space (C8 of the space)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.refs = tuple(float(x) for x in a.refs.split(",")) if a.refs else None
    a.kref = tuple(float(x) for x in a.kref.split(","))
    a.ks = tuple(float(x) for x in a.ks.split(","))
    D, rows, prob, z0, K, cache = setup(a)
    space = load_element(a.element_json)[1]
    if a.space:
        from stiffness_space import FloatSpace
        space = FloatSpace(a.space)
    npar = prob.nunk
    neq = prob.neq  # includes the alternating rows of a rotation-only rule (stiffness_chiral.py)
    print(f"{a.element}: {neq} equations ({len(rows)} symmetric), rule {os.path.basename(a.rule)} K={K} {npar} params, "
          f"slack {npar - neq}", flush=True)
    rate = None
    if a.rate_ks:
        rk = tuple(float(x) for x in a.rate_ks.split(","))
        rate = (rk, tuple(float(x) for x in a.rate_band.split(",")) if a.rate_band else rk)
    pool = Pool(a.workers, initializer=_init, initargs=(a.element_json, a.kref, a.ks, cache, D, rows, None, a.refs,
                                                        rate, a.space))
    log = {"element_json": a.element_json, "element": a.element, "rule": a.rule, "K": K, "neq": len(rows),
           "params": npar, "kref": a.kref, "rate": rate}

    if a.mode == "check":
        from stiffness_verify import lagrange_gradients_hp
        e, sp_, X, W = load_element(a.element_json)
        _, Xq, Wq = load_rule(a.rule)
        sc = Scorer(a.element_json, a.kref, a.ks, cache)
        t0 = time.time()
        Sf = sc.stiffness(Xq, Wq)
        t1 = time.time()
        Sh = quad_stiffness(lagrange_gradients_hp(sp_, X, Xq), Wq)
        t2 = time.time()
        print(f"stiffness max rel diff {np.abs(Sf - Sh).max() / np.abs(Sh).max():.2e} "
              f"(float {t1 - t0:.1f}s, 40-digit {t2 - t1:.1f}s)", flush=True)
        rf = sc.score(Xq, Wq)
        print("float-C score", json.dumps(rf), flush=True)
        A, n = bloch_ops(X, W, 0.5 * (Sh + Sh.transpose(0, 1, 3, 2)))
        err = {k: max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k * k) / (k * k)
                      for d in DIRS) for k in sorted(set(a.ks) | set(a.kref))}
        print("40-digit errors", {k: float(v) for k, v in err.items()}, flush=True)
        log.update({"float": rf, "hp_errors": {str(k): float(v) for k, v in err.items()}})
        json.dump(log, open(a.out, "w"), indent=1)
        return

    if a.mode == "score":
        _, Xq, Wq = load_rule(a.rule)
        r = pool.map(_score_rule, [("rule", Xq, Wq)])[0]
        print(json.dumps(r), flush=True)
        log["result"] = r
        json.dump(log, open(a.out, "w"), indent=1)
        return

    if a.mode == "trace":
        t0 = time.time()
        pts, ends = trace(prob, z0, space, a.h, a.hmax)
        i0 = [i for i, (s, _) in enumerate(pts) if s == 0.0][0]
        pick = sorted(set(range(i0 % a.every, len(pts), a.every)) | {0, i0, len(pts) - 1})
        print(f"traced {len(pts)} points, s in [{pts[0][0]:.3f}, {pts[-1][0]:.3f}], ends {ends}, "
              f"scoring {len(pick)} [{time.time() - t0:.0f}s]", flush=True)
        tasks = []
        for i in pick:
            X, W = prob.nodes(pts[i][1])
            tasks.append((i, X, W))
        res = []
        for r in pool.imap(_score_rule, tasks):
            i = r["tag"]
            r.update({"s": pts[i][0], "z": list(map(float, pts[i][1]))})
            res.append(r)
            print(f"  s {pts[i][0]:+.4f}  lmax {r['bloch_lambda_max']:.5g}  " +
                  " ".join(f"e{k} {v:.3g}" for k, v in r["dispersion_error"].items()) +
                  f"  score {r['score']:.4g}  min w*n {r['min_weight_x_n']:.3f}  c7 {r['c7']}", flush=True)
        log.update({"ends": ends, "points": res})
        ok = [r for r in res if r["c7"]]
        best = min(ok, key=lambda r: r["score"])
        start = [r for r in res if r["s"] == 0.0][0]
        print(f"best s {best['s']:+.4f} score {best['score']:.4g} (start {start['score']:.4g})", flush=True)
        log["best"] = best
        if a.name:
            zb = np.array(best["z"])
            rj = rule_json(prob, zb, a.name, a.element, D, len(rows),
                           f"stiffness_family.py trace from {os.path.basename(a.rule)}, s = {best['s']:.4f}, "
                           f"kref {a.kref}")
            json.dump(rj, open(a.out.replace(".json", f"_{a.name}.json"), "w"), indent=1)
        json.dump(log, open(a.out, "w"), indent=1)
        return

    # opt: compass search in the tangent space
    z, f = correct(prob, z0)
    X, W = prob.nodes(z)
    cur = pool.map(_score_rule, [(0, X, W)])[0]
    cur["z"] = list(map(float, z))
    hist = [cur]
    sig = a.sigma
    print(f"start score {cur['score']:.4g} lmax {cur['bloch_lambda_max']:.5g}", flush=True)
    rng = np.random.default_rng(1)
    for it in range(a.iters):
        N = null_basis(prob.residual_jac(z)[1])
        m = N.shape[1]
        Q = np.linalg.qr(rng.standard_normal((m, m)))[0] if m > 1 else np.eye(1)
        dirs = [N @ Q[:, j] * s for j in range(m) for s in (1, -1)]
        trials, tasks = [], []
        for j, d in enumerate(dirs):
            zt, ft = correct(prob, z + sig * d)
            if ft < 1e-24 and admissible(prob, zt, space, check_c7=False)[0]:
                Xt, Wt = prob.nodes(zt)
                trials.append(zt)
                tasks.append((len(trials) - 1, Xt, Wt))
        res = pool.map(_score_rule, tasks) if tasks else []
        good = [r for r in res if r["c7"] and np.isfinite(r["score"])]
        b = min(good, key=lambda r: r["score"]) if good else None
        if b and b["score"] < cur["score"]:
            z = trials[b["tag"]]
            b["z"] = list(map(float, z))
            cur = b
            hist.append(cur)
            sig = min(sig * 1.5, 0.2)
        else:
            sig /= 2
        print(f"it {it}: {len(tasks)}/{len(dirs)} trials, score {cur['score']:.4g} lmax "
              f"{cur['bloch_lambda_max']:.5g} e {cur.get('e_guard', float('nan')):.3g} sigma {sig:.3g}", flush=True)
        log.update({"history": hist, "best": cur})
        json.dump(log, open(a.out, "w"), indent=1)
        if sig < 1e-4:
            break
    if a.name:
        rj = rule_json(prob, z, a.name, a.element, D, len(rows),
                       f"stiffness_family.py opt from {os.path.basename(a.rule)}, kref {a.kref}")
        json.dump(rj, open(a.out.replace(".json", f"_{a.name}.json"), "w"), indent=1)
    json.dump(log, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
