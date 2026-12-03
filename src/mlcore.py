"""Core algebra for symmetric mass-lumped simplex elements.

Everything here is pure Python plus numpy. The exact parts (space dimensions,
equation counts, representation characters) use integer/rational arithmetic;
the nonlinear solve uses float64.

Conventions
-----------
d          : simplex dimension (2 = triangle, 3 = tetrahedron)
barycentric coordinates x_0..x_d, sum = 1
the reference simplex has volume 1 for all integrals here (weights sum to 1)
space U(p0,...,pd): span of all barycentric monomials x^alpha with
           |alpha| = p_m and |support(alpha)| >= m + 1, for m = 0..d
           (Mulder 2026 notation: S[eta_m (x) P_{p_m-m-1}], eta_m = x_0...x_m)
"""

from fractions import Fraction
from itertools import permutations, combinations_with_replacement
from math import factorial, comb
import numpy as np


# ---------------------------------------------------------------- monomials

def monomials(deg, nvars):
    """All exponent tuples of total degree deg in nvars variables."""
    if nvars == 1:
        return [(deg,)]
    out = []
    for first in range(deg, -1, -1):
        for rest in monomials(deg - first, nvars - 1):
            out.append((first,) + rest)
    return out


def multinomial(exps):
    n = sum(exps)
    r = factorial(n)
    for e in exps:
        r //= factorial(e)
    return r


def partition_of(exps):
    return tuple(sorted(exps, reverse=True))


def n_distinct_perms(exps):
    return multinomial([list(exps).count(v) for v in set(exps)])


def distinct_perms(exps):
    return sorted(set(permutations(exps)))


def simplex_integral(exps, d):
    """Integral of prod x_i^e_i over the simplex divided by its volume."""
    num = factorial(d)
    for e in exps:
        num *= factorial(e)
    return Fraction(num, factorial(sum(exps) + d))


# ---------------------------------------------------------------- space U

def space_generators(d, pm):
    """Monomial generators of U(p0..pd): list of exponent tuples (varying degree)."""
    gens = set()
    for m, p in enumerate(pm):
        if p is None:
            continue
        for a in monomials(p, d + 1):
            if sum(1 for e in a if e > 0) >= m + 1:
                gens.add(a)
    return sorted(gens, key=lambda a: (sum(a), a))


def homogenize(alpha, D):
    """x^alpha * (sum x)^(D-|alpha|) as dict exps -> int coefficient."""
    k = D - sum(alpha)
    out = {}
    for kap in monomials(k, len(alpha)):
        e = tuple(a + b for a, b in zip(alpha, kap))
        out[e] = out.get(e, 0) + multinomial(kap)
    return out


PRIMES = (2305843009213693951, 4611686018427387847)  # 2^61-1, another 62-bit prime


def modular_basis_rows(rows, ncols, prime):
    """Gaussian elimination mod prime on sparse integer rows (dicts col->int).

    Returns indices of rows forming a basis (greedy, in order)."""
    pivots = {}  # pivot col -> reduced row (dict)
    chosen = []
    for idx, row in enumerate(rows):
        r = {c: v % prime for c, v in row.items() if v % prime}
        while r:
            c = min(r)
            if c in pivots:
                prow = pivots[c]
                f = r[c]
                for cc, vv in prow.items():
                    nv = (r.get(cc, 0) - f * vv) % prime
                    if nv:
                        r[cc] = nv
                    else:
                        r.pop(cc, None)
            else:
                inv = pow(r[c], prime - 2, prime)
                pivots[c] = {cc: (vv * inv) % prime for cc, vv in r.items()}
                chosen.append(idx)
                break
    return chosen


def orbit_monomials(lam, d):
    """All distinct permutations of a partition padded to d+1 entries."""
    lam = tuple(lam) + (0,) * (d + 1 - len(lam))
    return distinct_perms(lam)


def generators_from_spec(d, p, extras):
    """P_p plus the monomial orbits of the given partitions."""
    gens = set(monomials(p, d + 1))
    for lam in extras:
        gens.update(orbit_monomials(lam, d))
    return sorted(gens, key=lambda a: (sum(a), a))


class Space:
    """A symmetric element space spanned by barycentric monomials, with a monomial basis.

    Either pm = (p0..pd) (Mulder's U) or gens = explicit list of exponent tuples."""

    def __init__(self, d, pm=None, gens=None):
        self.d = d
        self.pm = tuple(pm) if pm is not None else None
        if gens is None:
            gens = space_generators(d, pm)
        gens = sorted(set(gens), key=lambda a: (sum(a), a))
        self.gens = gens
        self.P = max(sum(a) for a in gens)
        mons = monomials(self.P, d + 1)
        col = {m: i for i, m in enumerate(mons)}
        rows = [{col[e]: c for e, c in homogenize(a, self.P).items()} for a in gens]
        b1 = modular_basis_rows(rows, len(mons), PRIMES[0])
        b2 = modular_basis_rows(rows, len(mons), PRIMES[1])
        assert b1 == b2, "modular ranks disagree"
        self.basis = [gens[i] for i in b1]  # exponent tuples, evaluate as x^alpha
        self.dim = len(self.basis)
        self._mons = mons
        self._col = col

    def homog_matrix(self):
        """Dense float matrix of the homogenized basis (dim x #monomials of degree P)."""
        B = np.zeros((self.dim, len(self._mons)))
        for i, a in enumerate(self.basis):
            for e, c in homogenize(a, self.P).items():
                B[i, self._col[e]] = c
        return B

    def character(self, perm):
        """Trace of the permutation action on U (exact integer, via a float solve)."""
        B = self.homog_matrix()
        permuted_col = [self._col[tuple(e[perm[i]] for i in range(self.d + 1))] for e in self._mons]
        Bg = B[:, permuted_col]
        # Bg = C B  ->  C = Bg B^+ ; use least squares on full-row-rank B
        C = np.linalg.lstsq(B.T, Bg.T, rcond=None)[0].T
        t = np.trace(C)
        assert abs(t - round(t)) < 1e-6, t
        return int(round(t))

    def eval_basis(self, X):
        """X: (npts, d+1) barycentric points -> (npts, dim) values."""
        E = np.array(self.basis, dtype=float)
        return np.prod(X[:, None, :] ** E[None, :, :], axis=2)


def face_space(space):
    """The trace space on the face x_d = 0, as a (d-1)-dimensional Space."""
    gens = [a[:-1] for a in space.gens if a[-1] == 0]
    return Space(space.d - 1, gens=gens)


# ---------------------------------------------------------------- equations

def symmetrized_rank_basis(vectors):
    """Exact row reduction of Fraction vectors (dicts key->Fraction); returns reduced basis."""
    basis = []  # list of (pivot key, dict)
    for v in vectors:
        r = dict(v)
        for pk, prow in basis:
            if pk in r:
                f = r[pk]
                for k, val in prow.items():
                    nv = r.get(k, 0) - f * val
                    if nv:
                        r[k] = nv
                    else:
                        r.pop(k, None)
        r = {k: val for k, val in r.items() if val}
        if r:
            pk = max(r)
            inv = 1 / r[pk]
            r = {k: val * inv for k, val in r.items()}
            # back-substitute into existing rows for a reduced basis
            nb = []
            for qk, qrow in basis:
                if pk in qrow:
                    f = qrow[pk]
                    qrow = {k: qrow.get(k, 0) - f * r.get(k, 0) for k in set(qrow) | set(r)}
                    qrow = {k: val for k, val in qrow.items() if val}
                nb.append((qk, qrow))
            basis = nb + [(pk, r)]
    return [row for _, row in basis]


def invariant_equations(space, q, criterion="new"):
    """Exactness conditions for a symmetric rule, as invariant functions.

    criterion "new": exact on U (x) P_q   (Geevers 2018, q = p - 2)
    criterion "old": exact on P_{q + P}
    Returns (D, rows) where each row is a dict partition -> Fraction coefficient of m_lambda
    (monomial symmetric polynomial of degree D)."""
    d = space.d
    D = space.P + q
    vecs = []
    if criterion == "old":
        gen_products = [(m, 1) for m in monomials(D, d + 1)]
        seen = set()
        for e, _ in gen_products:
            lam = partition_of(e)
            if lam not in seen:
                seen.add(lam)
                vecs.append({lam: Fraction(1)})
    else:
        seen = set()
        for a in space.basis:
            for g in monomials(q, d + 1):
                prod = tuple(x + y for x, y in zip(a, g))
                vec = {}
                for e, c in homogenize(prod, D).items():
                    lam = partition_of(e)
                    vec[lam] = vec.get(lam, 0) + Fraction(c, n_distinct_perms(e))
                key = tuple(sorted(vec.items()))
                if key in seen:
                    continue
                seen.add(key)
                vecs.append(vec)
    rows = symmetrized_rank_basis(vecs)
    return D, rows


class EquationSystem:
    """Numerical evaluation of the invariant exactness equations."""

    def __init__(self, d, D, rows):
        self.d = d
        self.D = D
        parts = sorted({lam for r in rows for lam in r})
        self.parts = parts
        pidx = {lam: i for i, lam in enumerate(parts)}
        self.C = np.zeros((len(rows), len(parts)))
        self.rhs = np.zeros(len(rows))
        for j, r in enumerate(rows):
            tot = Fraction(0)
            terms = []
            for lam, c in r.items():
                self.C[j, pidx[lam]] = float(c)
                term = c * n_distinct_perms(lam) * simplex_integral(lam, d)
                terms.append(float(term))
                tot += term
            self.rhs[j] = float(tot)
            # scale the row so that its integral terms have unit norm
            s = 1.0 / np.sqrt(sum(t * t for t in terms))
            self.C[j] *= s
            self.rhs[j] *= s
        # exponents of all distinct perms per partition
        self.exps = []
        self.owner = []
        for i, lam in enumerate(parts):
            for e in distinct_perms(lam):
                self.exps.append(e)
                self.owner.append(i)
        self.exps = np.array(self.exps, dtype=float)
        self.owner = np.array(self.owner)
        self.nparts = len(parts)
        # integer exponents, x_i^(e_i - 1) indices, and the term -> partition summation matrix
        self._E = self.exps.astype(np.intp)
        self._Em1 = np.maximum(self._E - 1, 0)
        self._maxe = int(self._E.max())
        self._cols = np.arange(d + 1)
        self._S = np.zeros((len(self._E), self.nparts))
        self._S[np.arange(len(self._E)), self.owner] = 1.0

    def msym(self, x):
        """Values of m_lambda at barycentric points x: (npts, d+1) -> (npts, nparts),
        and gradients (npts, nparts, d+1)."""
        n = self.d + 1
        P = np.empty((x.shape[0], n, self._maxe + 1))  # P[p, i, k] = x_i^k
        P[:, :, 0] = 1.0
        for k in range(1, self._maxe + 1):
            P[:, :, k] = P[:, :, k - 1] * x
        F = P[:, self._cols, self._E]               # (npts, nterms, n): x_i^e_i
        G = self._E * P[:, self._cols, self._Em1]   # d/dx_i of x_i^e_i
        # products over all coordinates except i, via prefix and suffix products
        pre = np.ones_like(F)
        suf = np.ones_like(F)
        for i in range(1, n):
            pre[:, :, i] = pre[:, :, i - 1] * F[:, :, i - 1]
        for i in range(n - 2, -1, -1):
            suf[:, :, i] = suf[:, :, i + 1] * F[:, :, i + 1]
        vals = pre[:, :, -1] * F[:, :, -1]
        grads = (G * pre * suf).transpose(0, 2, 1)  # (npts, n, nterms)
        mv = vals @ self._S
        mg = (grads @ self._S).transpose(0, 2, 1)
        return mv, mg


# ---------------------------------------------------------------- orbits

class OrbitType:
    def __init__(self, name, d, size, dim_face, A, b, check):
        self.name = name
        self.d = d
        self.size = size
        self.dim_face = dim_face  # 0 vertex, 1 edge, 2 face, 3 interior
        self.A = np.array(A, dtype=float).reshape(d + 1, -1) if A else np.zeros((d + 1, 0))
        self.b = np.array(b, dtype=float)
        self.nparams = self.A.shape[1]
        self.check = check  # params -> bool (valid region)

    def rep(self, t):
        return self.A @ t + self.b

    def points(self, t):
        r = tuple(self.rep(t))
        return np.array(sorted(set(permutations(r))))


def _pos(*v):
    return all(x > 1e-9 for x in v)


def orbit_types(d):
    if d == 2:
        return [
            OrbitType("V", 2, 3, 0, None, [1, 0, 0], lambda t: True),
            OrbitType("E2", 2, 3, 1, None, [.5, .5, 0], lambda t: True),
            OrbitType("E", 2, 6, 1, [[1], [-1], [0]], [0, 1, 0],
                      lambda t: _pos(t[0], .5 - t[0])),
            OrbitType("C", 2, 1, 2, None, [1/3, 1/3, 1/3], lambda t: True),
            OrbitType("I3", 2, 3, 2, [[1], [1], [-2]], [0, 0, 1],
                      lambda t: _pos(t[0], 1 - 2 * t[0]) and abs(t[0] - 1/3) > 1e-6),
            OrbitType("I6", 2, 6, 2, [[1, 0], [0, 1], [-1, -1]], [0, 0, 1],
                      lambda t: _pos(t[0], t[1], 1 - t[0] - t[1]) and
                      min(abs(t[0] - t[1]), abs(1 - 2 * t[0] - t[1]), abs(1 - t[0] - 2 * t[1])) > 1e-6),
        ]
    if d == 3:
        return [
            OrbitType("V", 3, 4, 0, None, [1, 0, 0, 0], lambda t: True),
            OrbitType("E2", 3, 6, 1, None, [.5, .5, 0, 0], lambda t: True),
            OrbitType("E", 3, 12, 1, [[1], [-1], [0], [0]], [0, 1, 0, 0],
                      lambda t: _pos(t[0], .5 - t[0])),
            OrbitType("F3", 3, 4, 2, None, [1/3, 1/3, 1/3, 0], lambda t: True),
            OrbitType("F", 3, 12, 2, [[1], [1], [-2], [0]], [0, 0, 1, 0],
                      lambda t: _pos(t[0], 1 - 2 * t[0]) and abs(t[0] - 1/3) > 1e-6),
            OrbitType("F6", 3, 24, 2, [[1, 0], [0, 1], [-1, -1], [0, 0]], [0, 0, 1, 0],
                      lambda t: _pos(t[0], t[1], 1 - t[0] - t[1]) and
                      min(abs(t[0] - t[1]), abs(1 - 2 * t[0] - t[1]), abs(1 - t[0] - 2 * t[1])) > 1e-6),
            OrbitType("C", 3, 1, 3, None, [.25, .25, .25, .25], lambda t: True),
            OrbitType("I4", 3, 4, 3, [[1], [1], [1], [-3]], [0, 0, 0, 1],
                      lambda t: _pos(t[0], 1 - 3 * t[0]) and abs(t[0] - .25) > 1e-6),
            OrbitType("I6", 3, 6, 3, [[1], [1], [-1], [-1]], [0, 0, .5, .5],
                      lambda t: _pos(t[0], .5 - t[0]) and abs(t[0] - .25) > 1e-6),
            OrbitType("I12", 3, 12, 3, [[1, 0], [1, 0], [0, 1], [-2, -1]], [0, 0, 0, 1],
                      lambda t: _pos(t[0], t[1], 1 - 2 * t[0] - t[1]) and
                      min(abs(t[0] - t[1]), abs(1 - 3 * t[0] - t[1]), abs(1 - 2 * t[0] - 2 * t[1]),
                          abs(t[0] - .25)) > 1e-6),
            OrbitType("I24", 3, 24, 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]], [0, 0, 0, 1],
                      lambda t: _pos(t[0], t[1], t[2], 1 - t[0] - t[1] - t[2]) and
                      _distinct4(t)),
        ]
    raise ValueError(d)


def _distinct4(t):
    v = [t[0], t[1], t[2], 1 - t[0] - t[1] - t[2]]
    return min(abs(v[i] - v[j]) for i in range(4) for j in range(i + 1, 4)) > 1e-6


def generic_params(ot, rng):
    while True:
        if ot.nparams == 0:
            return np.zeros(0)
        t = rng.uniform(0.02, 0.48, ot.nparams) / (1 if ot.nparams == 1 else ot.nparams * 0.8)
        if ot.check(t):
            return t


def orbit_character(ot, perm, rng=np.random.default_rng(12345)):
    """Number of points of a generic orbit fixed by the permutation."""
    t = generic_params(ot, rng)
    pts = ot.points(t)
    return sum(1 for p in pts if np.allclose(p[list(perm)], p))


def conjugacy_reps(d):
    n = d + 1
    reps = {}
    for perm in permutations(range(n)):
        # cycle type
        seen, ct = set(), []
        for i in range(n):
            if i in seen:
                continue
            j, L = i, 0
            while j not in seen:
                seen.add(j)
                j = perm[j]
                L += 1
            ct.append(L)
        key = tuple(sorted(ct))
        reps.setdefault(key, perm)
    return reps
