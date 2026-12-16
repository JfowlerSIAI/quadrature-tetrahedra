"""Signed small-kh Bloch dispersion (F23 tool) for an element whose space comes from spaceopt.py.

bloch_hp.BlochHP builds its double-double stiffness from the element's own monomial space. A spaceopt space is
given instead by float rows U (n x nm) over the degree-D homogeneous monomials. Here, with U, the nodes and the
weights taken as exact binary values:
  * V[i, k] = u_k(X_i) and C = V^-1 by 40-digit Decimal Gauss-Jordan (nodes on the plane, as bary_decimal);
    the Lagrange functions over the monomials are C' = U^T C, also in Decimal, split to double-double;
  * the monomial stiffness S_ab[m, m'] = avg over the tet of d_a x^m d_b x^m' is exact (Fractions), split to dd;
  * per Kuhn tet, K = sum_ab Cm_ab C'^T S_ab C' in dd (the "x 6" convention of BlochHP.stiffness).
BlochHP.dispersion then gives delta(k, d) by dd Rayleigh quotients with the k-independent floor subtracted.

usage (from src/): space_hp.py ELEMENT.json SPACE.json [SPACE.json ...] --out OUT.json
          [--ks 0.5,0.75,1,1.25,1.5,2,2.5,3] [--band 0.75,1,1.25]
SPACE may be 'own' for the element's own space with exact stiffness (bloch_hp.py's 'exact').
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import pickle
import hashlib
import time
from decimal import Decimal, getcontext
from fractions import Fraction
import numpy as np

from mlcore import simplex_integral
from fem_test import bary_decimal
from stiffness_family import _dd_add, _dd_mul, ROOT
from bloch_hp import BlochHP, rate_summary, DIRS_RATE


def _split(v):
    hi = float(v)
    return hi, float(v - (Decimal(hi) if isinstance(v, Decimal) else Fraction(hi)))


def lagrange_monomial_coeffs(X, U, mons, digits=40):
    """C' (nm, n) in dd: phi_j = sum_m C'[m, j] x^m."""
    getcontext().prec = digits
    n, nm = U.shape
    Xd = bary_decimal(X)
    maxe = max(max(m) for m in mons)
    Ud = [[Decimal(float(v)) for v in row] for row in U]
    V = []
    for x in Xd:
        pw = [[Decimal(1)] * (maxe + 1) for _ in range(4)]
        for i in range(4):
            for e in range(1, maxe + 1):
                pw[i][e] = pw[i][e - 1] * x[i]
        xm = [pw[0][m[0]] * pw[1][m[1]] * pw[2][m[2]] * pw[3][m[3]] for m in mons]
        V.append([sum((a * b for a, b in zip(row, xm)), Decimal(0)) for row in Ud])
    M = [V[i] + [Decimal(int(i == j)) for j in range(n)] for i in range(n)]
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
    C = [row[n:] for row in M]  # (n, n): phi_j = sum_k C[k][j] u_k
    hi, lo = np.zeros((nm, n)), np.zeros((nm, n))
    UdT = list(zip(*Ud))  # (nm, n)
    for m in range(nm):
        col = UdT[m]
        nz = [(k, u) for k, u in enumerate(col) if u]
        for j in range(n):
            v = sum((u * C[k][j] for k, u in nz), Decimal(0))
            hi[m, j], lo[m, j] = _split(v)
    return hi, lo


def monomial_stiffness_dd(mons, cache):
    """S[a][b] = (hi, lo) (nm, nm): exact average over the tet of d_a x^m d_b x^m' (reference xi_a = x_a, x0 = 1 - sum)."""
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    nm = len(mons)
    intc = {}

    def integ(e):
        if e not in intc:
            intc[e] = simplex_integral(e, 3)
        return intc[e]

    def dm(alpha, a):
        t = []
        for i, s in ((a, 1), (0, -1)):
            if alpha[i]:
                e = list(alpha)
                e[i] -= 1
                t.append((s * alpha[i], tuple(e)))
        return t

    D = [[dm(m, a) for m in mons] for a in (1, 2, 3)]
    S = {}
    for a in range(3):
        for b in range(a, 3):
            hi, lo = np.zeros((nm, nm)), np.zeros((nm, nm))
            for i in range(nm):
                for j in range(nm):
                    v = Fraction(0)
                    for ci, ei in D[a][i]:
                        for cj, ej in D[b][j]:
                            v += ci * cj * integ(tuple(x + y for x, y in zip(ei, ej)))
                    hi[i, j], lo[i, j] = _split(v)
            S[a, b] = (hi, lo)
            if a != b:
                S[b, a] = (hi.T.copy(), lo.T.copy())
    pickle.dump(S, open(cache, "wb"))
    return S


def _dd_matmul(Ah, Al, Bh, Bl):
    """(Ah + Al) @ (Bh + Bl) in dd, accumulating over the inner index."""
    Rh = np.zeros((Ah.shape[0], Bh.shape[1]))
    Rl = np.zeros_like(Rh)
    for k in range(Ah.shape[1]):
        ph, pl = _dd_mul(Ah[:, k:k + 1], Al[:, k:k + 1], Bh[k:k + 1, :], Bl[k:k + 1, :])
        Rh, Rl = _dd_add(Rh, Rl, ph, pl)
    return Rh, Rl


def space_tag(path, U):
    return os.path.basename(path).replace(".json", "") + "_" + hashlib.sha1(U.tobytes()).hexdigest()[:10]


_SMEM = {}


def reference_sl6_dd(X, U, mons, cache_tag):
    """{(a, b): (hi, lo)}: the reference stiffness x 6 of the space's Lagrange basis in double-double."""
    D = sum(mons[0])
    if D not in _SMEM:
        _SMEM[D] = monomial_stiffness_dd(mons, os.path.join(ROOT, "scratch", f"stiff_mon_dd_D{D}.pkl"))
    S = _SMEM[D]
    cpath = os.path.join(ROOT, "scratch", f"lagCm_{cache_tag}.pkl") if cache_tag else None
    if cache_tag is None:  # spaceopt --objective rate: one-off candidate, no cache
        Ch, Cl = lagrange_monomial_coeffs(X, U, mons)
    elif os.path.exists(cpath):
        Ch, Cl = pickle.load(open(cpath, "rb"))
    else:
        Ch, Cl = lagrange_monomial_coeffs(X, U, mons)
        pickle.dump((Ch, Cl), open(cpath, "wb"))
    Sl6 = {}
    for a in range(3):
        for b in range(a, 3):
            Th, Tl = _dd_matmul(S[a, b][0], S[a, b][1], Ch, Cl)          # (nm, n)
            Rh, Rl = _dd_matmul(Ch.T.copy(), Cl.T.copy(), Th, Tl)         # (n, n)
            Sl6[a, b] = (Rh, Rl)
            if a != b:
                Sl6[b, a] = (Rh.T.copy(), Rl.T.copy())
    return Sl6


def reference_sl(X, path):
    """Float reference stiffness (rounded from double-double) of a spaceopt space file at nodes X."""
    d = json.load(open(path))
    U = np.array(d["space_rows_homog_D"])
    Sl6 = reference_sl6_dd(X, U, [tuple(m) for m in d["monomials"]], space_tag(path, U))
    Sl = np.array([[(Sl6[a, b][0] + Sl6[a, b][1]) / 6.0 for b in range(3)] for a in range(3)])
    return 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))


def space_stiffness_dd(hp, X, U, mons, cache_tag):
    """Per-tet dd element matrices (x 6) and the float reference Sl, for BlochHP.dispersion."""
    Sl6 = reference_sl6_dd(X, U, mons, cache_tag)
    n = U.shape[0]
    Ks = []
    for Cm in hp.C:
        kh, kl = np.zeros((n, n)), np.zeros((n, n))
        for a in range(3):
            for b in range(3):
                if Cm[a, b]:
                    th, tl = _dd_mul(Sl6[a, b][0], Sl6[a, b][1], Cm[a, b], 0.0)
                    kh, kl = _dd_add(kh, kl, th, tl)
        Ks.append((0.5 * (kh + kh.T), 0.5 * (kl + kl.T)))
    Sl = np.array([[(Sl6[a, b][0] + Sl6[a, b][1]) / 6.0 for b in range(3)] for a in range(3)])
    return Ks, 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element_json")
    ap.add_argument("spaces", nargs="+")
    ap.add_argument("--ks", default="0.5,0.75,1,1.25,1.5,2,2.5,3")
    ap.add_argument("--band", default="0.75,1,1.25")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ks = tuple(float(x) for x in a.ks.split(","))
    band = tuple(float(x) for x in a.band.split(","))
    hp = BlochHP(a.element_json)
    res = []
    for sp in a.spaces:
        t0 = time.time()
        if sp == "own":
            Ks, Sl = hp.exact_stiffness()
        else:
            d = json.load(open(sp))
            U = np.array(d["space_rows_homog_D"])
            mons = [tuple(m) for m in d["monomials"]]
            tag = space_tag(sp, U)
            Ks, Sl = space_stiffness_dd(hp, hp.X, U, mons, tag)
        delta, lm = hp.dispersion(Ks, Sl, ks)
        r = rate_summary(delta, ks, hp.p, hp.n, lm, band)
        r.update({"space": sp, "unknowns_per_cell": hp.n, "bloch_lambda_max": lm,
                  "floor": [float(f) for f in hp.last_floor],
                  "dirs": [list(map(float, d_)) for d_ in DIRS_RATE],
                  "delta": {str(k): v for k, v in delta.items()},
                  "dispersion_error": {str(k): float(max(abs(v) for v in delta[k])) for k in ks},
                  "seconds": round(time.time() - t0, 1)})
        res.append(r)
        print(f"{os.path.basename(sp)}: floor {max(map(abs, hp.last_floor)):.1e}  lmax {lm:.6g}  score {r['score']:.5g}  "
              f"Cmax {r['Cmax']:.4g}  " + " ".join(f"C{k} {v:.3g}" for k, v in r["C"].items()) + "  rates "
              + " ".join(f"{k}:{v:.2f}" for k, v in r["rates"].items()) + f"  [{r['seconds']}s]", flush=True)
        json.dump({"element": a.element_json, "ks": ks, "band": band, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
