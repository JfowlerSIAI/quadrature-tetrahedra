"""Signed Bloch dispersion at small kh, below the double-precision eigensolver floor (F23).

The dense Bloch eigensolve (p6_dispersion.bloch_ops + eigh) has an absolute error of about eps * lambda_max, so at
degree 5 (lambda_max ~ 4e4) the relative eigenvalue error e(kh) cannot be resolved below about 1e-11 / (kh)^2.
That hides the range kh ~ 0.5-1.2 that sets the mesh cost at errors 1e-10 to 1e-13.

Here the acoustic eigenvalue is instead the Rayleigh quotient of the double-precision eigenvector y,
    lambda = y^H K(theta) y / y^H M y,
with K and M in double-double arithmetic: the 40-digit Lagrange coefficients (stiffness_family.lagrange_coeffs_hp),
the gradients at the rule points and their weighted products in dd, the Bloch phases from 50-digit Decimal
cos/sin. The Rayleigh quotient is second order in the eigenvector error (~eps * lambda_max / gap), so the result
is accurate to ~1e-20 absolute. The element's nodes, weights and the rule's points and weights are taken as exact
binary values (their own 1e-16 inexactness is a consistency perturbation of relative size 1e-16).

delta(k, d) = lambda / k^2 - 1 is returned with its sign. The rate objective ("rate") is
    n_cell * sqrt(lambda_max) * Cmax^(2/p),   Cmax = max over k in --ks and d in DIRS_RATE of |delta| / k^(2p),
i.e. the F15 cost score with the worst error constant over the band instead of e(kh = 3): a rule whose error has a
sign change (good at one kh, worse below it) is charged for the worst kh.

  python src/bloch_hp.py ../results/elements/ML5n129q.json --rules exact ../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json \
      --ks 0.5,0.75,1,1.25,1.5,2,3 --out ../results/stiffness/rate/ML5n129q_rules.json
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import hashlib
import json
import pickle
import sys
import time
from decimal import Decimal, getcontext
import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fem_test import load_element, kuhn_mesh
from p6_dispersion import bloch_ops
from stiffness_family import lagrange_coeffs_hp, lagrange_gradients_dd, _dd_add, _dd_mul, ROOT
from stiffness_verify import load_rule

K0 = 0.1  # kh of the floor measurement
EXACT_RULE = os.path.join(ROOT, "stiffness", "atlas", "CA-T3-16-248-PI-CH.json")  # degree 16: exact up to U(.., 9)


def _dirs():
    """Directions up to the Kuhn lattice's symmetry (axis permutations, d -> -d): every sign class of the index
    vectors of the 11 Dirichlet modes used by cost_compare.py ((1,1,1), (2,1,1), (2,2,1), (3,1,1)) plus the axes."""
    from itertools import permutations, product
    reps = {}
    for base in ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 1, 1)):
        for sg in product((1, -1), repeat=3):
            v = tuple(s * b for s, b in zip(sg, base))
            key = min(min(p, tuple(-x for x in p)) for p in permutations(v))
            reps.setdefault(key, v)
    return [np.array(v, float) / np.linalg.norm(v) for v in sorted(reps.values(), key=lambda v: (sorted(map(abs, v)), v))]


DIRS_RATE = _dirs()


# ---------------------------------------------------------------- dd helpers

def dd_sum0(h, l):
    """Sum over axis 0 of a dd array by pairwise reduction."""
    while h.shape[0] > 1:
        if h.shape[0] % 2:
            z = np.zeros((1,) + h.shape[1:])
            h, l = np.concatenate([h, z]), np.concatenate([l, z])
        m = h.shape[0] // 2
        h, l = _dd_add(h[:m], l[:m], h[m:], l[m:])
    return h[0], l[0]


def dd_total(h, l):
    hh, ll = dd_sum0(h.ravel(), l.ravel())
    return Decimal(float(hh)) + Decimal(float(ll))


def _cos_sin(phi):
    """cos, sin of a Decimal angle by Taylor series (current context precision)."""
    c, s, t, k = Decimal(0), Decimal(0), Decimal(1), 0
    while True:
        if k % 4 == 0:
            c += t
        elif k % 4 == 1:
            s += t
        elif k % 4 == 2:
            c -= t
        else:
            s -= t
        k += 1
        t = t * phi / k
        if k > 10 and abs(t) < Decimal(10) ** (-getcontext().prec):
            return c, s


def _dd_of(x):
    h = float(x)
    return h, float(x - Decimal(h))


# ---------------------------------------------------------------- the operator

class BlochHP:
    def __init__(self, element_path, cache=None, space_path=None):
        self.e, self.space, self.X, self.W = load_element(element_path)
        self.p = self.e["degree"]
        if space_path:  # F26: a spaceopt space; rule stiffness from its 40-digit monomial Lagrange coefficients
            from stiffness_space import FloatSpace, lagrange_coeffs
            self.space = FloatSpace(space_path)
            self.Chi, self.Clo = lagrange_coeffs(self.space, self.X)
        else:
            if cache is None:
                h = hashlib.sha1(open(element_path, "rb").read()).hexdigest()[:10]
                cache = os.path.join(ROOT, "scratch",
                                     "lagC_" + os.path.basename(element_path).replace(".json", f"_{h}.pkl"))
            if os.path.exists(cache):
                self.Chi, self.Clo = pickle.load(open(cache, "rb"))
            else:
                self.Chi, self.Clo = lagrange_coeffs_hp(self.space, self.X)
                pickle.dump((self.Chi, self.Clo), open(cache, "wb"))
        # the lattice: same dof numbering as p6_dispersion.bloch_ops
        tets = kuhn_mesh(1)
        keys, self.dofs, self.shifts, self.C = {}, [], [], []
        for T in tets:
            P = self.X @ T
            canon = np.mod(np.round(P, 12), 1.0)
            self.shifts.append(np.round(P - canon).astype(int))
            d = []
            for c in canon:
                k = tuple(np.round(c * 1e8).astype(np.int64))
                keys.setdefault(k, len(keys))
                d.append(keys[k])
            self.dofs.append(np.array(d))
            B = (T[1:] - T[0]).T
            detB = abs(np.linalg.det(B))
            Cm = detB * np.linalg.inv(B) @ np.linalg.inv(B).T
            assert np.allclose(Cm, np.round(Cm)), "Kuhn tet with a non-integer metric"
            self.C.append(np.round(Cm))
        self.n = len(keys)
        # lumped mass x 6 (volume-1 weights; the 1/6 cancels against the stiffness's)
        Mh, Ml = np.zeros(self.n), np.zeros(self.n)
        for d in self.dofs:
            for i, j in enumerate(d):
                Mh[j], Ml[j] = _dd_add(Mh[j], Ml[j], self.W[i], 0.0)
        self.Mh, self.Ml = Mh, Ml

    def stiffness(self, Xq, Wq):
        """Per-tet element matrices x 6 in dd: list of (Kh, Kl), and the float reference Sl for bloch_ops."""
        nq = len(Xq)
        Gh, Gl = lagrange_gradients_dd(self.space, Xq, self.Chi, self.Clo, split=True)
        G = [(Gh[a * nq:(a + 1) * nq], Gl[a * nq:(a + 1) * nq]) for a in range(3)]
        wq = np.asarray(Wq, float)
        S = {}
        for a in range(3):
            # w_q * G_a in dd
            wh, wl = _dd_mul(G[a][0], G[a][1], wq[:, None], np.zeros((nq, 1)))
            for b in range(a, 3):
                ph, pl = _dd_mul(wh[:, :, None], wl[:, :, None], G[b][0][:, None, :], G[b][1][:, None, :])
                S[a, b] = dd_sum0(ph, pl)
                if a != b:
                    S[b, a] = (S[a, b][0].T.copy(), S[a, b][1].T.copy())
        Ks = []
        n = self.X.shape[0]
        for Cm in self.C:
            kh, kl = np.zeros((n, n)), np.zeros((n, n))
            for a in range(3):
                for b in range(3):
                    if Cm[a, b]:
                        th, tl = _dd_mul(S[a, b][0], S[a, b][1], Cm[a, b], 0.0)
                        kh, kl = _dd_add(kh, kl, th, tl)
            kh, kl = 0.5 * (kh + kh.T), 0.5 * (kl + kl.T)  # exact symmetrization (the dd products are symmetric to 1 ulp)
            Ks.append((kh, kl))
        Sl = np.array([[(S[a, b][0] + S[a, b][1]) / 6.0 for b in range(3)] for a in range(3)])
        Sl = 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))
        return Ks, Sl

    def exact_stiffness(self):
        _, Xq, Wq = load_rule(EXACT_RULE)
        assert int(np.array(self.space.basis).sum(1).max()) <= 9, "EXACT_RULE is degree 16: needs U(...) degree <= 9"
        return self.stiffness(Xq, Wq)

    def rayleigh(self, Ks, theta, y):
        """y^H K(theta) y / y^H M y in Decimal; theta a float 3-vector, y complex (n,) taken as exact."""
        getcontext().prec = 50
        yr, yi = np.ascontiguousarray(y.real), np.ascontiguousarray(y.imag)
        num_h, num_l = [], []
        cache = {}
        for (kh, kl), d, sh in zip(Ks, self.dofs, self.shifts):
            # phases exp(i sh . theta) in dd
            prh, prl, pih, pil = (np.zeros(len(d)) for _ in range(4))
            for i, s in enumerate(sh):
                key = tuple(s)
                if key not in cache:
                    phi = sum((Decimal(int(si)) * Decimal(float(t)) for si, t in zip(s, theta)), Decimal(0))
                    c, sn = _cos_sin(phi)
                    cache[key] = _dd_of(c) + _dd_of(sn)
                prh[i], prl[i], pih[i], pil[i] = cache[key]
            # z = ph * y   (dd complex)
            a1 = _dd_mul(prh, prl, yr[d], 0.0)
            a2 = _dd_mul(pih, pil, yi[d], 0.0)
            zrh, zrl = _dd_add(a1[0], a1[1], -a2[0], -a2[1])
            b1 = _dd_mul(prh, prl, yi[d], 0.0)
            b2 = _dd_mul(pih, pil, yr[d], 0.0)
            zih, zil = _dd_add(b1[0], b1[1], b2[0], b2[1])
            # Re(conj z_i z_j) = zr_i zr_j + zi_i zi_j
            r1 = _dd_mul(zrh[:, None], zrl[:, None], zrh[None, :], zrl[None, :])
            r2 = _dd_mul(zih[:, None], zil[:, None], zih[None, :], zil[None, :])
            Ph, Pl = _dd_add(r1[0], r1[1], r2[0], r2[1])
            eh, el = _dd_mul(kh, kl, Ph, Pl)
            num_h.append(eh.ravel()); num_l.append(el.ravel())
        num = dd_total(np.concatenate(num_h), np.concatenate(num_l))
        a = _dd_mul(yr, 0.0, yr, 0.0)
        b = _dd_mul(yi, 0.0, yi, 0.0)
        y2h, y2l = _dd_add(a[0], a[1], b[0], b[1])
        mh, ml = _dd_mul(self.Mh, self.Ml, y2h, y2l)
        den = dd_total(mh, ml)
        return num / den

    def dispersion(self, Ks, Sl, ks, dirs=None, check=False):
        """{k: [delta(k, d) for d in dirs]} (signed, Decimal -> float) and lambda_max (float)."""
        dirs = DIRS_RATE if dirs is None else dirs
        A, n = bloch_ops(self.X, self.W, Sl)
        s = 1 / np.sqrt((self.Mh + self.Ml) / 6.0)  # any scaling gives a valid Rayleigh quotient vector
        lm = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
        out, dbl = {}, {}
        for k in (K0,) + tuple(ks):
            row, rowd = [], []
            for dvec in dirs:
                theta = k * dvec
                w, V = eigh(A(theta), subset_by_index=[0, 0])
                y = s * V[:, 0]
                lam = self.rayleigh(Ks, theta, y)
                k2 = sum(Decimal(float(t)) ** 2 for t in theta)
                row.append(float(lam / k2 - 1))
                rowd.append(float(w[0] / float(k2) - 1))
            out[k], dbl[k] = row, rowd
        # consistency floor: the inputs' own ~1e-16 inexactness shifts lambda by a k-independent relative amount
        # (seen as |delta| ~ 3e-16 flat below kh ~ 0.3); measured at K0, where C k^10 ~ 1e-21, and subtracted
        floor = out.pop(K0)
        dbl.pop(K0)
        out = {k: [v - f for v, f in zip(row, floor)] for k, row in out.items()}
        self.last_floor = floor
        return (out, float(lm), dbl) if check else (out, float(lm))


def rate_summary(delta, ks, p, n, lm, band):
    """Error constants |delta| / k^(2p): per k the worst direction; the band maximum; the rate objective."""
    C = {k: max(abs(v) for v in delta[k]) / k ** (2 * p) for k in ks}
    Cmax = max(C[k] for k in band)
    # local rates between successive ks, worst direction at each k
    kk = sorted(ks)
    e = {k: max(abs(v) for v in delta[k]) for k in kk}
    rates = {f"{a}-{b}": float(np.log(e[b] / e[a]) / np.log(b / a)) for a, b in zip(kk, kk[1:])}
    return {"C": {str(k): float(v) for k, v in C.items()}, "Cmax": float(Cmax), "rates": rates,
            "score": float(n * np.sqrt(lm) * Cmax ** (2 / p))}


class RateScorer:
    """stiffness_family-compatible scorer for the rate objective."""

    def __init__(self, element_path, ks, band, cache=None, space_path=None):
        self.hp = BlochHP(element_path, None if space_path else cache, space_path)
        self.space, self.p = self.hp.space, self.hp.p
        self.ks, self.band = tuple(ks), tuple(band)

    def score(self, Xq, Wq):
        Ks, Sl = self.hp.stiffness(Xq, Wq)
        delta, lm = self.hp.dispersion(Ks, Sl, self.ks)
        r = rate_summary(delta, self.ks, self.p, self.hp.n, lm, self.band)
        r.update({"unknowns_per_cell": self.hp.n, "bloch_lambda_max": lm,
                  "floor": float(max(abs(f) for f in self.hp.last_floor)),
                  "dispersion_error": {str(k): float(max(abs(v) for v in delta[k])) for k in self.ks},
                  "delta": {str(k): v for k, v in delta.items()}, "e_guard": r["Cmax"]})
        return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element_json")
    ap.add_argument("--rules", nargs="+", required=True, help="rule JSONs, or 'exact'")
    ap.add_argument("--ks", default="0.5,0.75,1,1.25,1.5,2,3")
    ap.add_argument("--band", default="0.75,1,1.25", help="ks whose worst constant enters the rate objective")
    ap.add_argument("--check", action="store_true", help="also report the plain double eigh delta")
    ap.add_argument("--space", default="", help="F26: spaceopt.py output; rules are applied to this space")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ks = tuple(float(x) for x in a.ks.split(","))
    band = tuple(float(x) for x in a.band.split(","))
    hp = BlochHP(a.element_json, space_path=a.space or None)
    res = []
    for rp in a.rules:
        t0 = time.time()
        if rp == "exact":
            name = "exact"
            Ks, Sl = hp.exact_stiffness()
        else:
            name, Xq, Wq = load_rule(rp)
            Ks, Sl = hp.stiffness(Xq, Wq)
        delta, lm, *rest = hp.dispersion(Ks, Sl, ks, check=a.check)
        r = rate_summary(delta, ks, hp.p, hp.n, lm, band)
        r.update({"rule": name, "path": rp, "unknowns_per_cell": hp.n, "bloch_lambda_max": lm,
                  "floor": [float(f) for f in hp.last_floor],
                  "dirs": [list(map(float, d)) for d in DIRS_RATE], "delta": {str(k): v for k, v in delta.items()},
                  "seconds": round(time.time() - t0, 1)})
        if rest:
            r["delta_double"] = {str(k): v for k, v in rest[0].items()}
        res.append(r)
        print(f"{name}: floor {max(map(abs, hp.last_floor)):.1e}  lmax {lm:.6g}  score {r['score']:.5g}  Cmax {r['Cmax']:.4g}  "
              + " ".join(f"C{k} {v:.3g}" for k, v in r["C"].items()) + "  rates "
              + " ".join(f"{k}:{v:.2f}" for k, v in r["rates"].items()) + f"  [{r['seconds']}s]", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({"element": a.element_json, "ks": ks, "band": band, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
