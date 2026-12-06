"""Quadrature rules for the stiffness matrix of mass-lumped tetrahedra (Geevers et al. 2019).

A symmetric rule (points x', weights w') for the element stiffness must satisfy
  C6  w' > 0,
  C7  spurious-free: grad u = 0 at every point only for constant u in U,
  C8  exact on P_{p-1} (x) DU, DU = span of all first partial derivatives of U.
Points are kept in the closed tetrahedron.

This module computes the invariant equations of C8 exactly (rational arithmetic) and
compares their number with that of a full degree-D rule, D = (P - 1) + (p - 1).

  python src/stiffness_rule.py count ML4n72 ML5n129 ...
"""

import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import (Space, monomials, homogenize, partition_of, n_distinct_perms,
                    symmetrized_rank_basis)

ELEMENTS = {  # name: (p, U(p0..p3)) ; the published ones are for validation
    "ML2n15": (2, None, [(1, 1, 1, 0), (1, 1, 1, 1)]),
    "ML3n32": (3, (3, 3, 4, 5), None),
    "ML4n60": (4, None, "P4+Bf*P2+Be*(P2+Bf)"),
    "ML4n61": (4, None, "P4+Bf*P2+Be*(P2+Bf+Be)"),
    "ML4n65": (4, None, "P4+Bf*(P2+Bf)+Be*(P2+Bf+Be)"),
    "ML4n72": (4, (4, 5, 5, 7), None),
    "ML4n88": (4, (4, 5, 6, 7), None),
    "ML4n94": (4, (4, 6, 6, 7), None),
    "ML5n115": (5, None, "ML5n115"),
    "ML5n129": (5, (5, 6, 7, 8), None),
    "ML6n238": (6, (6, 6, 8, 11), None),
    "ML6n272": (6, (6, 7, 9, 11), None),
    "ML6n283": (6, (6, 6, 8, 12), None),
    "ML6n298": (6, (6, 6, 10, 11), None),
    "ML6n311b": (6, (6, 6, 9, 12), None),
}


def _orbit(e):
    from itertools import permutations
    return sorted(set(permutations(e)))


def _geevers_space(spec):
    """Monomial generators for the spaces written in Geevers' bubble notation."""
    d = 3
    gens = set(monomials(4, 4))
    bf = [(1, 1, 1, 0)]  # orbit generated below
    be = (1, 1, 1, 1)

    def times(a, b):
        return tuple(x + y for x, y in zip(a, b))

    def orbit_set(es):
        s = set()
        for e in es:
            s.update(_orbit(e))
        return s

    Bf = orbit_set(bf)
    P2 = set(monomials(2, 4)) | set(monomials(1, 4)) | set(monomials(0, 4))
    gens |= {times(f, q) for f in Bf for q in P2}             # Bf*P2
    gens |= {times(be, q) for q in P2}                        # Be*P2
    gens |= {times(be, f) for f in Bf}                        # Be*Bf
    if "Be*(P2+Bf+Be)" in spec:
        gens.add(times(be, be))
    if "Bf*(P2+Bf)" in spec:
        gens |= {times(f, g) for f in Bf for g in Bf}
    return sorted(gens)


def element_space(name):
    p, pm, extra = ELEMENTS[name]
    if pm is not None:
        return p, Space(3, pm=pm)
    if isinstance(extra, list):
        gens = set(monomials(2, 4))
        for e in extra:
            gens.update(_orbit(e))
        return p, Space(3, gens=sorted(gens))
    if extra == "ML5n115":
        from mlcore import generators_from_spec
        ex = [(4, 1, 1), (3, 2, 1), (3, 3, 1), (4, 1, 1, 1), (4, 2, 1, 1), (3, 2, 2, 1)]
        return p, Space(3, gens=generators_from_spec(3, 5, ex))
    return p, Space(3, gens=_geevers_space(extra))


def homog_poly(alpha, D):
    return {e: Fraction(c) for e, c in homogenize(alpha, D).items()}


def derivative(poly, i, j):
    """d/dlambda_i - d/dlambda_j of a homogeneous polynomial (dict exps -> coeff)."""
    out = {}
    for e, c in poly.items():
        for k, s in ((i, 1), (j, -1)):
            if e[k]:
                f = list(e)
                f[k] -= 1
                f = tuple(f)
                out[f] = out.get(f, 0) + s * c * e[k]
    return {e: c for e, c in out.items() if c}


def grad_space(space):
    """A basis of DU as homogeneous polynomials of degree P - 1 (Cartesian derivatives
    are combinations of d/dl_i - d/dl_3, i = 0, 1, 2)."""
    P = space.P
    polys = []
    for a in space.basis:
        h = homog_poly(a, P)
        for i in range(3):
            g = derivative(h, i, 3)
            if g:
                polys.append(g)
    return polys


def c8_vectors(space, p):
    """Symmetrized vectors (coefficients of m_lambda) of all products DU x P_{p-1}."""
    D = (space.P - 1) + (p - 1)
    seen, vecs = set(), []
    for g in grad_space(space):
        for q in monomials(p - 1, 4):
            vec = {}
            for e, c in g.items():
                prod = tuple(x + y for x, y in zip(e, q))
                for f, cc in homogenize(prod, D).items():
                    lam = partition_of(f)
                    vec[lam] = vec.get(lam, 0) + c * Fraction(cc, n_distinct_perms(f))
            vec = {k: v for k, v in vec.items() if v}
            # normalise to make duplicate detection effective
            if not vec:
                continue
            piv = vec[max(vec)]
            key = tuple(sorted((k, v / piv) for k, v in vec.items()))
            if key in seen:
                continue
            seen.add(key)
            vecs.append(vec)
    return D, vecs


def c8_equations(space, p):
    D, vecs = c8_vectors(space, p)
    return D, symmetrized_rank_basis(vecs)


def full_count(D):
    """Number of invariant equations of a full degree-D symmetric tetrahedral rule."""
    return len({partition_of(e) for e in monomials(D, 4)})


if __name__ == "__main__":
    if sys.argv[1] == "count":
        for name in sys.argv[2:]:
            p, sp = element_space(name)
            D, rows = c8_equations(sp, p)
            print(f"{name}: dim U {sp.dim}, P {sp.P}, D {D}, C8 equations {len(rows)}, "
                  f"full P_{D} {full_count(D)}", flush=True)
