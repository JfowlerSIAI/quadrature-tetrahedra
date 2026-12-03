"""High-precision Newton polish of a found element (Python decimal, no extra packages).

The invariant exactness equations are rebuilt exactly (rationals), then Newton's
method runs at --digits precision. For a one-parameter family (unknowns =
equations + k) the k parameters with the smallest Jacobian influence are frozen.
Quadratic convergence of the residual to ~10^-digits is strong numerical
evidence of an exact real solution nearby; it is not an interval certificate.
Writes the high-precision parameters and weights to --out (JSON, as strings).
"""

import argparse
import json
from decimal import Decimal, getcontext
from fractions import Fraction
import numpy as np

from mlcore import (Space, generators_from_spec, invariant_equations, distinct_perms, n_distinct_perms,
                    simplex_integral, orbit_types)
from mlsearch import parse_partitions


def D(x):
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(x)


def frac(x):
    return Fraction(x).limit_denominator(1000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("seed", type=int)
    ap.add_argument("--digits", type=int, default=60)
    ap.add_argument("--out", type=str)
    a = ap.parse_args()
    getcontext().prec = a.digits + 10
    head = sol = None
    for line in open(a.file):
        r = json.loads(line)
        if "header" in r and isinstance(r["header"], dict) and "pattern" in r["header"]:
            head = r["header"]
        if r.get("seed") == a.seed and "weights" in r:
            sol = r
    d, p = head["d"], head["p"]
    space = Space(d, pm=tuple(head["pm"])) if head.get("pm") else \
        Space(d, gens=generators_from_spec(d, p, parse_partitions(head.get("extras", ""))))
    Dg, rows = invariant_equations(space, p - 2, "new")
    parts = sorted({lam for r in rows for lam in r})
    C = [[D(r.get(lam, Fraction(0))) for lam in parts] for r in rows]
    rhs = [D(sum(c * n_distinct_perms(lam) * simplex_integral(lam, d) for lam, c in r.items())) for r in rows]
    perms = [distinct_perms(lam) for lam in parts]
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in head["pattern"] for _ in range(k)]
    A = [[[D(frac(v)) for v in row] for row in o.A] for o in orbits]
    b = [[D(frac(v)) for v in o.b] for o in orbits]
    sizes = [D(o.size) for o in orbits]
    npar = [o.nparams for o in orbits]
    z = [D(x) for t in sol["params"] for x in t] + [D(w) for w in sol["weights"]]
    nP = sum(npar)
    nW = len(orbits)
    neq = len(rows)

    def rep(k, t):
        return [b[k][i] + sum(A[k][i][j] * t[j] for j in range(npar[k])) for i in range(d + 1)]

    def mvals(x):
        vals, grads = [], []
        for pl in perms:
            v = Decimal(0)
            g = [Decimal(0)] * (d + 1)
            for e in pl:
                term = Decimal(1)
                for i in range(d + 1):
                    if e[i]:
                        term *= x[i] ** e[i]
                v += term
                for i in range(d + 1):
                    if e[i]:
                        gt = Decimal(e[i]) * (x[i] ** (e[i] - 1) if e[i] > 1 else Decimal(1))
                        for j in range(d + 1):
                            if j != i and e[j]:
                                gt *= x[j] ** e[j]
                        g[i] += gt
            vals.append(v)
            grads.append(g)
        return vals, grads

    def F(z):
        ts, i = [], 0
        for k in range(nW):
            ts.append(z[i:i + npar[k]])
            i += npar[k]
        w = z[nP:]
        R = [-r for r in rhs]
        J = [[Decimal(0)] * (nP + nW) for _ in range(neq)]
        col = 0
        for k in range(nW):
            x = rep(k, ts[k])
            mv, mg = mvals(x)
            cm = [sum(C[j][l] * mv[l] for l in range(len(parts))) for j in range(neq)]
            for j in range(neq):
                R[j] += w[k] * sizes[k] * cm[j]
                J[j][nP + k] = sizes[k] * cm[j]
            for q in range(npar[k]):
                dm = [sum(mg[l][i] * A[k][i][q] for i in range(d + 1)) for l in range(len(parts))]
                for j in range(neq):
                    J[j][col + q] = w[k] * sizes[k] * sum(C[j][l] * dm[l] for l in range(len(parts)))
            col += npar[k]
        return R, J

    def solve(M, v):
        n = len(v)
        M = [row[:] + [v[i]] for i, row in enumerate(M)]
        for c in range(n):
            piv = max(range(c, n), key=lambda r: abs(M[r][c]))
            M[c], M[piv] = M[piv], M[c]
            for r in range(c + 1, n):
                f = M[r][c] / M[c][c]
                for cc in range(c, n + 1):
                    M[r][cc] -= f * M[c][cc]
        x = [Decimal(0)] * n
        for c in range(n - 1, -1, -1):
            x[c] = (M[c][n] - sum(M[c][cc] * x[cc] for cc in range(c + 1, n))) / M[c][c]
        return x

    # choose which unknowns to freeze for a square system: drop the columns of the float
    # Jacobian whose removal keeps it best conditioned
    R, J = F(z)
    Jf = np.array([[float(v) for v in row] for row in J])
    free = list(range(nP + nW))
    extra = len(free) - neq
    frozen = []
    for _ in range(extra):
        best = None
        for c in free:
            if c >= nP:
                continue  # never freeze weights
            cols = [x for x in free if x != c]
            s = np.linalg.svd(Jf[:, cols], compute_uv=False)
            score = s[-1] / s[0]
            if best is None or score > best[0]:
                best = (score, c)
        free.remove(best[1])
        frozen.append(best[1])
    print(f"unknowns {nP + nW}, equations {neq}, frozen parameter columns {frozen}")
    for it in range(12):
        R, J = F(z)
        nr = max(abs(r) for r in R)
        print(f"iter {it}: max |residual| = {float(nr):.3e}", flush=True)
        if nr < Decimal(10) ** (-a.digits):
            break
        Js = [[row[c] for c in free] for row in J]
        dz = solve(Js, [-r for r in R])
        for c, v in zip(free, dz):
            z[c] += v
    ts, i = [], 0
    for k in range(nW):
        ts.append(z[i:i + npar[k]])
        i += npar[k]
    w = z[nP:]
    print("min weight:", float(min(w)))
    if a.out:
        json.dump({"source": a.file, "seed": a.seed, "digits": a.digits, "frozen_columns": frozen,
                   "max_residual": str(nr), "pattern": head["pattern"],
                   "params": [[str(v) for v in t] for t in ts], "weights_per_node": [str(v) for v in w],
                   "orbit_representatives_barycentric": [[str(v) for v in rep(k, ts[k])] for k in range(nW)]},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
