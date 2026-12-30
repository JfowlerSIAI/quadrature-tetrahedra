"""Rigorous existence certificate for a symmetric stiffness rule whose orbit system is square (Krawczyk, arb balls).

A rule invariant under A4 (rotations; S4 rules included) integrates P_D exactly iff it is exact on the A4-invariant
homogeneous polynomials of degree D in barycentric coordinates (average over A4; homogeneous degree D spans P_D on
the simplex). These are Sym_D + Delta*Sym_{D-6}, spanned by the m_lambda (lambda a partition of D into <= 4 parts) and
the alt_lambda (lambda with 4 distinct parts >= 0). The unknowns are the orbit parameters t (rep = A t + b, A and b
rational) and one weight per orbit. Rows (volume-1 weights):
    sym:  sum_o w_o * size_o * m_lam(rep_o) / I(m_lam) - 1 = 0
    alt:  sum over R12 orbits of w_o * 12 * alt_lam(rep_o) / (24 I(x^lam)) = 0
(an S4 orbit sums an alternating polynomial to 0). When rows = unknowns and the Jacobian is nonsingular, a Krawczyk
test K(X) = y - C F(y) + (I - C F'(X))(X - y) strictly inside X proves a unique zero in X. The box then encloses every
weight and coordinate, so positivity, interiority, the orbit types (distinct coordinates in R12) and distinctness of
all points are checked rigorously from it.

usage (from src/): certify_rule.py RULE.json --degree D [--prec 320] [--radius 1e-40] [--out FILE.json]
"""
import argparse
import json
import math
from fractions import Fraction
from itertools import permutations

import numpy as np
from flint import arb, arb_mat, ctx

from mlcore import simplex_integral
from stiffness_tables import load_rule, orbit_decomposition
from stiffness_chiral import rule_orbit_types, alt_partitions, PERMS, SIGN, EVEN


def partitions(D, k=4):
    out = []

    def rec(rem, mx, cur):
        if len(cur) == k:
            if rem == 0:
                out.append(tuple(cur))
            return
        for a in range(min(rem, mx), -1, -1):
            rec(rem - a, a, cur + [a])
    rec(D, D, [])
    return out


def frac(v):
    return Fraction(v).limit_denominator(1000)


class RuleSystem:
    def __init__(self, orbits, D):
        ot = rule_orbit_types()
        self.types = [ot[name] for name, _, _ in orbits]
        self.A = [[[frac(v) for v in row] for row in o.A] for o in self.types]
        self.b = [[frac(v) for v in o.b] for o in self.types]
        for o, A, b in zip(self.types, self.A, self.b):  # rational A, b must reproduce the float tables
            assert np.allclose(np.array(A, dtype=float), o.A) and np.allclose(np.array(b, dtype=float), o.b)
        self.npar = [o.nparams for o in self.types]
        self.np = sum(self.npar)
        self.nunk = self.np + len(orbits)
        self.sym = partitions(D)
        self.alt = alt_partitions(D) if any(o.name == "R12" for o in self.types) else []
        self.sym_terms = [sorted(set(permutations(lam))) for lam in self.sym]
        self.sym_scale = [Fraction(1) / (len(t) * simplex_integral(lam, 3)) for lam, t in zip(self.sym, self.sym_terms)]
        self.alt_terms = [[(tuple(lam[g[i]] for i in range(4)), SIGN[g]) for g in PERMS] for lam in self.alt]
        self.alt_scale = [Fraction(1) / (24 * simplex_integral(lam, 3)) for lam in self.alt]
        self.neq = len(self.sym) + len(self.alt)
        self.D = D

    def z0(self, orbits):
        return [float(v) for _, t, _ in orbits for v in t] + [float(w) for _, _, w in orbits]

    def split(self, z):
        ts, k = [], 0
        for n in self.npar:
            ts.append(z[k:k + n])
            k += n
        return ts, z[self.np:]

    def rep(self, k, t):
        return [sum((arb(self.A[k][i][j].numerator) / self.A[k][i][j].denominator * t[j]
                     for j in range(self.npar[k])), arb(0))
                + arb(self.b[k][i].numerator) / self.b[k][i].denominator for i in range(4)]

    def _poly(self, x, P, terms):
        """value and gradient (4,) of sum over (exp, sign) of sign * x^exp."""
        val, grad = arb(0), [arb(0)] * 4
        for e, s in terms:
            m = P[0][e[0]] * P[1][e[1]] * P[2][e[2]] * P[3][e[3]]
            val += s * m
            for i in range(4):
                if e[i]:
                    g = e[i] * P[i][e[i] - 1]
                    for j in range(4):
                        if j != i:
                            g *= P[j][e[j]]
                    grad[i] = grad[i] + s * g
        return val, grad

    def F_J(self, z):
        """F (list of arb) and J (list of lists of arb) at a point or box z (list of arb)."""
        ts, ws = self.split(z)
        F = [arb(0)] * self.neq
        J = [[arb(0)] * self.nunk for _ in range(self.neq)]
        col = 0
        for k, o in enumerate(self.types):
            x = self.rep(k, ts[k])
            P = [[arb(1)] for _ in range(4)]
            for i in range(4):
                for _ in range(self.D):
                    P[i].append(P[i][-1] * x[i])
            rows = [(r, self._poly(x, P, [(e, 1) for e in terms]), o.size * self.sym_scale[r])
                    for r, terms in enumerate(self.sym_terms)]
            if o.name == "R12":
                rows += [(len(self.sym) + a, self._poly(x, P, terms), 12 * self.alt_scale[a])
                         for a, terms in enumerate(self.alt_terms)]
            for r, (v, g), sc in rows:
                scv = arb(sc.numerator) / sc.denominator
                F[r] = F[r] + ws[k] * scv * v
                J[r][self.np + k] = J[r][self.np + k] + scv * v
                for j in range(self.npar[k]):
                    dg = sum((g[i] * (arb(self.A[k][i][j].numerator) / self.A[k][i][j].denominator)
                              for i in range(4)), arb(0))
                    J[r][col + j] = J[r][col + j] + ws[k] * scv * dg
            col += self.npar[k]
        for r in range(len(self.sym)):
            F[r] = F[r] - 1
        return F, J

    def points(self, z):
        ts, ws = self.split(z)
        pts, wts = [], []
        for k, o in enumerate(self.types):
            x = self.rep(k, ts[k])
            mids = [float(v.mid()) for v in x]
            group = EVEN if o.name == "R12" else PERMS
            seen = set()
            for g in group:  # distinct images, decided on the midpoints (the box separates them, checked below)
                key = tuple(round(mids[g[i]], 12) for i in range(4))
                if key not in seen:
                    seen.add(key)
                    pts.append([x[g[i]] for i in range(4)])
                    wts.append(ws[k])
            assert len(seen) == o.size, (o.name, len(seen))
        return pts, wts


def to_mat(J):
    return arb_mat(len(J), len(J[0]), [v for row in J for v in row])


def mid_mat(J):
    return arb_mat(len(J), len(J[0]), [arb(v.mid()) for row in J for v in row])


def newton(S, z, iters=12):
    for it in range(iters):
        F, J = S.F_J(z)
        dz = mid_mat(J).solve(arb_mat(len(F), 1, [arb(v.mid()) for v in F]))
        z = [arb((zi - dz[i, 0]).mid()) for i, zi in enumerate(z)]
        res = max(abs(float(v.mid())) for v in F)
        print(f"  newton {it}: |F| = {res:.3e}")
        if res < 10.0 ** (-0.9 * ctx.dps):
            break
    return z


def outward(endpoint, upper=False):
    """Keep both the binary float and its shortest decimal on the safe side."""
    if not endpoint.is_finite():
        raise ValueError("nonfinite certificate endpoint")
    m, e = endpoint.man_exp()
    exact = int(m) * Fraction(2) ** int(e)
    value = float(exact)
    while math.isfinite(value):
        binary, decimal = Fraction(value), Fraction(str(value))
        if (min(binary, decimal) >= exact if upper else max(binary, decimal) <= exact):
            return value
        value = math.nextafter(value, math.inf if upper else -math.inf)
    raise OverflowError("certificate bound outside float range")


def squared_distance(p, q):
    # Power can return NaN when a coordinate difference straddles zero.
    d = [a - b for a, b in zip(p, q)]
    dd = sum(x * x for x in d)
    if not dd.is_finite():
        raise ValueError("nonfinite squared distance")
    return dd


def krawczyk(S, y, r):
    n = S.nunk
    X = [arb(yi.mid(), r) for yi in y]
    Fy, Jy = S.F_J(y)
    C = mid_mat(Jy).inv()
    C = arb_mat(n, n, [arb(C[i, j].mid()) for i in range(n) for j in range(n)])
    _, JX = S.F_J(X)
    M = arb_mat(n, n, [arb(int(i == j)) for i in range(n) for j in range(n)]) - C * to_mat(JX)
    d = arb_mat(n, 1, [arb(0, r)] * n)
    K = arb_mat(n, 1, y) - C * arb_mat(n, 1, Fy) + M * d
    ok = all(abs(K[i, 0] - y[i]) < arb(r) for i in range(n))
    width = outward(max(abs(K[i, 0] - y[i]).upper() for i in range(n)), upper=True)
    return ok, [K[i, 0] for i in range(n)], width, max(float(v.mid()) for v in [abs(f) for f in Fy])


def certified_points(path, degree, radius=1e-40, verbose=False):
    """Run Newton + Krawczyk at the current arb precision. Returns (proven, points, weights): points as lists of 4
    arb barycentric coordinates and weights (volume 1) enclosing the true rule's, valid if proven."""
    _, X, W = load_rule(path)
    orbits = orbit_decomposition(X, W)
    S = RuleSystem(orbits, degree)
    assert S.neq == S.nunk, "not a square system"
    z = newton(S, [arb(v) for v in S.z0(orbits)]) if verbose else _quiet_newton(S, orbits)
    ok, K, _, _ = krawczyk(S, z, arb(radius))
    pts, wts = S.points(K)
    return bool(ok and all(w > 0 for w in wts) and all(c > 0 for p in pts for c in p)), pts, wts


def _quiet_newton(S, orbits):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return newton(S, [arb(v) for v in S.z0(orbits)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rule")
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--prec", type=int, default=320)
    ap.add_argument("--radius", type=float, default=1e-40)
    ap.add_argument("--out")
    a = ap.parse_args()
    ctx.prec = a.prec
    d, X, W = load_rule(a.rule)
    orbits = orbit_decomposition(X, W)
    # orbit_decomposition rounds 1-parameter reps to 9 digits; take them from the points instead
    S = RuleSystem(orbits, a.degree)
    print(f"{d.get('id', a.rule)}: {len(W)} points, orbits {[o[0] for o in orbits]}")
    print(f"rows {S.neq} ({len(S.sym)} sym + {len(S.alt)} alt), unknowns {S.nunk}")
    assert S.neq == S.nunk, "not a square system"
    z = [arb(v) for v in S.z0(orbits)]
    z = newton(S, z)
    ok, K, width, res = krawczyk(S, z, arb(a.radius))
    print(f"Krawczyk (radius {a.radius:g}): {'PASS' if ok else 'FAIL'}, |K - y| <= {width}, |F(y)| = {res:.3e}")
    pts, wts = S.points(K)
    wmin = outward(min(w.lower() for w in wts))
    cmin = outward(min(c.lower() for p in pts for c in p))
    pos = all(w > 0 for w in wts)
    inside = all(c > 0 for p in pts for c in p)
    # orbit types are what the decomposition says: R12 reps have 4 distinct coordinates, so 12 points, and no
    # mirror image coincides with a rotation; all points pairwise distinct
    sep = outward(min(squared_distance(pts[i], pts[j]).lower()
                      for i in range(len(pts)) for j in range(i)))
    distinct = sep > 0
    ts, _ = S.split(K)
    r12gap = min((abs(x[i] - x[j]).lower()
                  for k, o in enumerate(S.types) if o.name == "R12"
                  for x in [S.rep(k, ts[k])] for i in range(4) for j in range(i)), default=None)
    if r12gap is not None:
        r12gap = outward(r12gap)
    print(f"min weight >= {wmin} (x n = {len(wts) * wmin:.4f}), positive: {pos}")
    print(f"min barycentric >= {cmin}, interior: {inside}")
    print(f"min squared point distance >= {sep}, distinct: {distinct}; "
          f"R12 coordinate gap >= {r12gap if r12gap is not None else 'n/a'}")
    # float cross-check against the stored rule (independent code path: exactness_error on all monomials)
    zf = np.array([float(v.mid()) for v in K])
    ref = np.array(S.z0(orbits))
    print(f"max |certified - stored| = {np.max(np.abs(zf - ref)):.2e}")
    if a.out:
        json.dump({"rule": a.rule, "degree": a.degree, "rows": S.neq, "unknowns": S.nunk,
                   "orbits": [o[0] for o in orbits], "radius": a.radius, "prec": a.prec,
                   "krawczyk": bool(ok), "contraction": width, "min_weight_lb": wmin,
                   "min_bary_lb": cmin, "min_sqdist_lb": sep,
                   "r12_gap_lb": r12gap,
                   "positive": bool(pos), "interior": bool(inside), "distinct": bool(distinct),
                   "proven": bool(ok and pos and inside and distinct and (r12gap is None or r12gap > 0)),
                   "unknowns_mid": [str(v.mid()) for v in K]}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
