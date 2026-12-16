"""Rotation-only (A4) symmetric stiffness rules, such as the atlas rules A91 (CA-T3-11-91-PI-MPC) and
MPC203 (CA-T3-15-203-PI-MPC).

Those rules have, besides S4 orbits, 12-point orbits with four distinct barycentric coordinates: the images of a
point under the 12 even permutations (the rotations of the tetrahedron) only. Their mirror images are not in the
rule. stiffness_tables.orbit_decomposition knew only the S4 orbit types and failed on them (F26).

Orbit type R12: rep (t0, t1, t2, 1 - t0 - t1 - t2) as I24, points = its 12 even permutations.

Moment equations. The symmetric (m_lambda) rows of EquationSystem are S4-invariant, so they are constant on any
orbit and Problem.residual_jac handles R12 as it is (size 12). An A4-invariant rule must in addition be exact on
the A4-invariant polynomials that are not S4-invariant: the alternating ones, Delta * Sym. With
    alt_lam(x) = sum over sigma in S4 of sgn(sigma) x^(sigma lam),   lam with 4 distinct parts,
the integral over the tetrahedron is 0, an S4 orbit sums to 0, and an R12 orbit sums to 12 alt_lam(rep). So the
extra rows are
    sum over R12 orbits of w_o * 12 * alt_lam(rep_o) = 0,   lam a partition of D into 4 distinct parts (>= 0),
(homogeneous degree D spans P_D on the plane). These are all alternating rows of degree D, which is what the
C8 system needs when it has full degree (as for the F25/F26 face-move spaces, F26), and more than needed otherwise.
"""
import os
import sys
from itertools import permutations
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import OrbitType, orbit_types, simplex_integral, _distinct4, _pos
from mlsearch import Problem


def _parity(g):
    s, seen = 1, [False] * len(g)
    for i in range(len(g)):
        if not seen[i]:
            j, L = i, 0
            while not seen[j]:
                seen[j] = True
                j = g[j]
                L += 1
            s *= (-1) ** (L - 1)
    return s


PERMS = list(permutations(range(4)))
SIGN = {g: _parity(g) for g in PERMS}
EVEN = [g for g in PERMS if SIGN[g] == 1]


class R12(OrbitType):
    def __init__(self):
        super().__init__("R12", 3, 12, 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]], [0, 0, 0, 1],
                         lambda t: _pos(t[0], t[1], t[2], 1 - t[0] - t[1] - t[2]) and _distinct4(t))

    def points(self, t):
        r = self.rep(t)
        return np.array(sorted({tuple(r[list(g)]) for g in EVEN}))


def rule_orbit_types():
    """name -> OrbitType for rule orbits: the S4 types of orbit_types(3) and R12."""
    ot = {o.name: o for o in orbit_types(3)}
    ot["R12"] = R12()
    return ot


def alt_partitions(D):
    """Partitions of D into 4 distinct parts >= 0 (descending)."""
    out = []
    for a in range(D, -1, -1):
        for b in range(min(a - 1, D - a), -1, -1):
            for c in range(min(b - 1, D - a - b), -1, -1):
                d = D - a - b - c
                if 0 <= d < c:
                    out.append((a, b, c, d))
    return out


class ChiralProblem(Problem):
    """Problem with the alternating rows appended (they involve the R12 orbits only)."""

    def __init__(self, eqs, orbits):
        super().__init__(eqs, orbits)
        self.alt = alt_partitions(eqs.D)
        # every signed exponent vector sigma(lam), scaled so a row's terms are of the size of the integral of x^lam
        self.E = np.array([[lam[g[i]] for i in range(4)] for lam in self.alt for g in PERMS], dtype=float)
        self.sg = np.array([SIGN[g] for lam in self.alt for g in PERMS], dtype=float)
        self.own = np.repeat(np.arange(len(self.alt)), len(PERMS))
        self.scale = np.array([1.0 / (24 * float(simplex_integral(lam, 3))) for lam in self.alt])
        self.neq_sym = self.neq
        self.neq = self.neq_sym + len(self.alt)

    def _alt(self, x):
        """(nalt,), (nalt, 4): alt_lam(x) and its gradient."""
        F = x[None, :] ** self.E                       # (nterms, 4)
        v = self.sg * np.prod(F, axis=1)
        G = np.zeros_like(F)
        for i in range(4):
            Ei = self.E[:, i]
            dxi = np.where(Ei > 0, Ei * x[i] ** np.maximum(Ei - 1, 0), 0.0)
            G[:, i] = self.sg * dxi * np.prod(np.delete(F, i, axis=1), axis=1)
        val = np.zeros(len(self.alt))
        grad = np.zeros((len(self.alt), 4))
        np.add.at(val, self.own, v)
        np.add.at(grad, self.own, G)
        return val * self.scale, grad * self.scale[:, None]

    def residual_jac(self, z):
        n_all, self.neq = self.neq, self.neq_sym  # Problem sizes J by self.neq
        try:
            R, J = super().residual_jac(z)
        finally:
            self.neq = n_all
        ts, w = self.split(z)
        Ra = np.zeros(len(self.alt))
        Ja = np.zeros((len(self.alt), self.nunk))
        col = 0
        for k, (o, t) in enumerate(zip(self.orbits, ts)):
            if o.name == "R12":
                v, g = self._alt(o.rep(t))
                Ra += w[k] * 12 * v
                Ja[:, col:col + o.nparams] = w[k] * 12 * (g @ o.A)
                Ja[:, self.np + k] = 12 * v
            col += o.nparams
        return np.concatenate([R, Ra]), np.vstack([J, Ja])


def make_problem(eqs, orbit_objs):
    return ChiralProblem(eqs, orbit_objs) if any(o.name == "R12" for o in orbit_objs) else Problem(eqs, orbit_objs)
