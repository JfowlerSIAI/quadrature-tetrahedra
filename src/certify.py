"""Rigorous existence certificate for an element (Krawczyk test, exact rational intervals).

Proves that the invariant exactness equations F(z) = 0 have exactly one solution
in a box X = y + [-r, r]^n around the high-precision point y (from hiprec.py),
with the frozen columns held at their stored values. All arithmetic uses Python
Fractions; interval endpoints are rounded outward to a 2^-GRID grid after each
operation, so every enclosure is rigorous (no floating point anywhere in the proof;
floats are used only to choose the preconditioner C, which need not be exact).

Krawczyk: K(X) = y - C F(y) + (I - C F'(X)) (X - y). If K(X) lies in the interior
of X, F has a unique zero in X. The certificate then also encloses every weight and
node coordinate, so positivity and interiority are checked rigorously from the box.
"""

import argparse
import json
from fractions import Fraction
import numpy as np

from mlcore import (Space, generators_from_spec, invariant_equations, distinct_perms, n_distinct_perms,
                    simplex_integral, orbit_types)
from mlsearch import parse_partitions

GRID = 300
SCALE = 1 << GRID


def rdown(q):
    return Fraction((q.numerator * SCALE) // q.denominator, SCALE)


def rup(q):
    return Fraction(-((-q.numerator * SCALE) // q.denominator), SCALE)


class Iv:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = lo
        self.hi = lo if hi is None else hi

    def __add__(self, o):
        o = o if isinstance(o, Iv) else Iv(Fraction(o))
        return Iv(rdown(self.lo + o.lo), rup(self.hi + o.hi))

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        o = o if isinstance(o, Iv) else Iv(Fraction(o))
        return self + (-o)

    def __mul__(self, o):
        o = o if isinstance(o, Iv) else Iv(Fraction(o))
        c = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Iv(rdown(min(c)), rup(max(c)))

    __rmul__ = __mul__

    def pow(self, e):
        if e == 0:
            return Iv(Fraction(1))
        r = self
        for _ in range(e - 1):
            r = r * self
        if e % 2 == 0 and self.lo < 0 < self.hi:
            return Iv(Fraction(0), r.hi)
        return r

    def mag(self):
        return max(abs(self.lo), abs(self.hi))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="patternrun/jsonl file with the header (space and pattern)")
    ap.add_argument("hiprec", help="JSON written by hiprec.py")
    ap.add_argument("--radius", type=str, default="1e-30")
    ap.add_argument("--out", type=str)
    a = ap.parse_args()
    head = None
    for line in open(a.source, encoding="utf-8"):
        r = json.loads(line)
        if "header" in r and isinstance(r["header"], dict) and "pattern" in r["header"]:
            head = r["header"]
            break
    hp = json.load(open(a.hiprec, encoding="utf-8"))
    d, p = head["d"], head["p"]
    space = Space(d, pm=tuple(head["pm"])) if head.get("pm") else \
        Space(d, gens=generators_from_spec(d, p, parse_partitions(head.get("extras", ""))))
    D, rows = invariant_equations(space, p - 2, "new")
    parts = sorted({lam for rr in rows for lam in rr})
    C_eq = [[rr.get(lam, Fraction(0)) for lam in parts] for rr in rows]
    rhs = [sum(c * n_distinct_perms(lam) * simplex_integral(lam, d) for lam, c in rr.items()) for rr in rows]
    perms = [distinct_perms(lam) for lam in parts]
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in head["pattern"] for _ in range(k)]
    fr = lambda v: Fraction(v).limit_denominator(1000)
    A = [[[fr(v) for v in row] for row in o.A] for o in orbits]
    b = [[fr(v) for v in o.b] for o in orbits]
    sizes = [o.size for o in orbits]
    npar = [o.nparams for o in orbits]
    nP, nW, neq = sum(npar), len(orbits), len(rows)
    y_all = [Fraction(v) for t in hp["params"] for v in t] + [Fraction(v) for v in hp["weights_per_node"]]
    frozen = set(hp.get("frozen_columns", []))
    free = [c for c in range(nP + nW) if c not in frozen]
    assert len(free) == neq, (len(free), neq)
    radius = Fraction(a.radius)

    def reps(z):
        """Barycentric representatives (lists of Iv) per orbit for a vector z of Iv."""
        out, i = [], 0
        for k in range(nW):
            t = z[i:i + npar[k]]
            i += npar[k]
            out.append([Iv(b[k][c]) + sum((t[j] * A[k][c][j] for j in range(npar[k])), Iv(Fraction(0)))
                        if npar[k] else Iv(b[k][c]) for c in range(d + 1)])
        return out

    def msym(x, grad):
        vals, grads = [], []
        for pl in perms:
            v = Iv(Fraction(0))
            g = [Iv(Fraction(0)) for _ in range(d + 1)]
            for e in pl:
                pw = [x[i].pow(e[i]) for i in range(d + 1)]
                term = Iv(Fraction(1))
                for i in range(d + 1):
                    if e[i]:
                        term = term * pw[i]
                v = v + term
                if grad:
                    for i in range(d + 1):
                        if e[i]:
                            gt = Iv(Fraction(e[i])) * x[i].pow(e[i] - 1)
                            for j in range(d + 1):
                                if j != i and e[j]:
                                    gt = gt * pw[j]
                            g[i] = g[i] + gt
            vals.append(v)
            grads.append(g)
        return vals, grads

    def F_and_J(z, want_J):
        w = z[nP:]
        R = [Iv(-rhs[j]) for j in range(neq)]
        J = [[Iv(Fraction(0)) for _ in range(nP + nW)] for _ in range(neq)] if want_J else None
        col = 0
        for k, x in enumerate(reps(z)):
            mv, mg = msym(x, want_J)
            cm = [sum((mv[l] * C_eq[j][l] for l in range(len(parts)) if C_eq[j][l]), Iv(Fraction(0)))
                  for j in range(neq)]
            for j in range(neq):
                R[j] = R[j] + w[k] * sizes[k] * cm[j]
                if want_J:
                    J[j][nP + k] = cm[j] * sizes[k]
            if want_J:
                for q in range(npar[k]):
                    dm = [sum((mg[l][i] * A[k][i][q] for i in range(d + 1) if A[k][i][q]), Iv(Fraction(0)))
                          for l in range(len(parts))]
                    for j in range(neq):
                        s = sum((dm[l] * C_eq[j][l] for l in range(len(parts)) if C_eq[j][l]), Iv(Fraction(0)))
                        J[j][col + q] = w[k] * sizes[k] * s
            col += npar[k]
        return R, J

    y = [Iv(v) for v in y_all]
    X = [Iv(v - radius, v + radius) if c in free else Iv(v) for c, v in enumerate(y_all)]
    print(f"unknowns {nP + nW}, equations {neq}, frozen {sorted(frozen)}, box radius {float(radius):.1e}",
          flush=True)
    Fy, Jy = F_and_J(y, True)
    print(f"|F(y)| <= {float(max(f.mag() for f in Fy)):.3e}", flush=True)
    Jmid = np.array([[float((Jy[j][c].lo + Jy[j][c].hi) / 2) for c in free] for j in range(neq)])
    Cf = np.linalg.inv(Jmid)
    Cq = [[Fraction(float(v)) for v in row] for row in Cf]
    _, JX = F_and_J(X, True)
    print("interval Jacobian over the box computed", flush=True)
    n = neq
    # K = y - C F(y) + (I - C J(X)) (X - y)
    K = []
    for i in range(n):
        cf = sum((Fy[j] * Cq[i][j] for j in range(n)), Iv(Fraction(0)))
        acc = Iv(Fraction(0))
        for c_idx, c in enumerate(free):
            m = sum((JX[j][c] * Cq[i][j] for j in range(n)), Iv(Fraction(0)))
            m = Iv(Fraction(int(i == c_idx))) - m
            acc = acc + m * (X[c] - y[c])
        K.append(y[free[i]] - cf + acc)
    inside = all(X[c].lo < K[i].lo and K[i].hi < X[c].hi for i, c in enumerate(free))
    worst = max(float(max(K[i].hi - y[c].lo, y[c].hi - K[i].lo) / radius) for i, c in enumerate(free))
    print(f"Krawczyk K(X) inside int(X): {inside}  (max |K - y| / r = {worst:.3e})")
    # rigorous enclosures of weights and node coordinates from the box
    wmin = min(X[nP + k].lo for k in range(nW))
    rp = reps(X)
    coord_ok = True
    for k, x in enumerate(rp):
        for c in range(d + 1):
            structural_zero = npar[k] == 0 or not any(A[k][c])
            if not structural_zero and not x[c].lo > 0:
                coord_ok = False
    print(f"rigorous min weight >= {float(wmin):.6e}; all non-structural coordinates > 0: {coord_ok}")
    if a.out:
        json.dump({"source": a.source, "hiprec": a.hiprec, "radius": a.radius, "grid_bits": GRID,
                   "krawczyk_inside": inside, "max_K_offset_over_r": worst, "min_weight_lower": str(wmin),
                   "coordinates_positive": coord_ok, "frozen_columns": sorted(frozen)},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
