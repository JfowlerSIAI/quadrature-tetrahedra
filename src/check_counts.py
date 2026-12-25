"""Exact checks of the equation counts in FINDINGS.md and the paper (standard library only, about 1 s).

For Mulder's spaces U(p, p1, p2, p3) the accuracy equations split by sub-simplex into a vertex, an edge,
a face and an interior block (FINDINGS F3). This script compares that count with the rank of the
symmetrized products U * P_{p-2}, computed directly, and repeats three single checks:
  F14  U(5,5,7,8) is one of the spaces "P5 + 3 face orbits + 3 interior orbits";
  F15  the gap of the degree-6 spaces with p3 = 9;
  F29  the number of alternating moment equations of a rotation-invariant rule.
Ranks are taken modulo the prime 2^61 - 1. That gives lower bounds for the ranks over the rationals, and
each one is compared with a value counted independently.

  python src/check_counts.py
"""

from itertools import permutations
from math import comb, factorial

PRIME = (1 << 61) - 1


def monomials(deg, n):
    if n == 1:
        return [(deg,)]
    return [(a,) + r for a in range(deg, -1, -1) for r in monomials(deg - a, n - 1)]


def partitions(n, k, largest=None):
    """Partitions of n into at most k parts, padded with zeros to length k."""
    if k == 0:
        return [()] if n == 0 else []
    top = n if largest is None else min(n, largest)
    return [(a,) + r for a in range(top, -1, -1) for r in partitions(n - a, k - 1, a)]


def homogenize(a, deg):
    """x^a * (sum x)^(deg - |a|) as a dict of exponents."""
    out = {}
    for g in monomials(deg - sum(a), len(a)):
        c = factorial(sum(g))
        for e in g:
            c //= factorial(e)
        out[tuple(u + v for u, v in zip(a, g))] = c
    return out


def rank(rows):
    pivots = {}
    for row in rows:
        r = {k: c % PRIME for k, c in row.items() if c % PRIME}
        while r:
            k = min(r)
            if k not in pivots:
                inv = pow(r[k], PRIME - 2, PRIME)
                pivots[k] = {j: c * inv % PRIME for j, c in r.items()}
                break
            f = r[k]
            for j, c in pivots[k].items():
                v = (r.get(j, 0) - f * c) % PRIME
                if v:
                    r[j] = v
                else:
                    r.pop(j, None)
    return len(pivots)


def mulder(pm):
    return sorted({a for m, p in enumerate(pm) for a in monomials(p, 4) if sum(e > 0 for e in a) > m})


def plus_orbits(p, orbits):
    gens = set(monomials(p, 4))
    for lam in orbits:
        gens |= set(permutations(lam + (0,) * (4 - len(lam))))
    return sorted(gens)


def dimension_rows(gens, deg):
    return [homogenize(a, deg) for a in gens]


def equation_rank(gens, p):
    """Rank of the symmetrization of span(gens) * P_{p-2}; Sym(x^e) depends only on the sorted e."""
    deg = max(map(sum, gens)) + p - 2
    shapes = {tuple(sorted((u + v for u, v in zip(a, g)), reverse=True)) for a in gens for g in monomials(p - 2, 4)}
    rows = []
    for s in shapes:
        row = {}
        for e, c in homogenize(s, deg).items():
            k = tuple(sorted(e, reverse=True))
            row[k] = row.get(k, 0) + c
        rows.append(row)
    return rank(rows)


def blocks(pm):
    """(nodes, equations by block, unknowns by block) for U(p, p1, p2, p3), p <= p1 <= p2 <= p3."""
    p, p1, p2, p3 = pm
    nodes = 4 + 6 * (p1 - 1) + 4 * comb(p2 - 1, 2) + comb(p3 - 1, 3)
    eqs = [len(partitions(q, k)) for q, k in ((2 * p - 3, 1), (p1 + p - 4, 2), (p2 + p - 5, 3), (p3 + p - 6, 4))]
    # the one admissible pattern has the orbit types of the monomials of the block's degree;
    # an orbit whose exponents take v distinct values has 1 weight and v - 1 parameters
    unk = [1] + [sum(len(set(lam)) for lam in partitions(q, k)) for q, k in ((p1 - 2, 2), (p2 - 3, 3), (p3 - 4, 4))]
    return nodes, eqs, unk


def check(name, got, want):
    print(f"[{'ok' if got == want else 'FAIL'}] {name}: {got}" + ("" if got == want else f", expected {want}"))
    return got == want


def main():
    ok = True
    # space: (nodes, equations, unknowns - equations) as listed in F3, F13, F15, F16, F18 and the paper
    listed = {
        (4, 5, 5, 5): (56, 11, 0), (4, 5, 5, 6): (62, 13, 0), (4, 5, 6, 6): (78, 14, 1), (4, 6, 6, 6): (84, 15, 1),
        (4, 5, 5, 7): (72, 14, 2), (4, 5, 6, 7): (88, 15, 3), (4, 6, 6, 7): (94, 16, 3),
        (5, 5, 6, 7): (88, 21, -3), (5, 5, 6, 8): (103, 23, -1), (5, 5, 7, 7): (108, 22, -1), (5, 5, 7, 8): (123, 24, 1),
        (5, 6, 6, 8): (109, 23, 0), (5, 6, 7, 7): (114, 22, 0), (5, 7, 7, 7): (120, 23, 0), (5, 6, 6, 9): (130, 27, 1),
        (5, 6, 7, 8): (129, 24, 2), (5, 7, 7, 8): (135, 25, 2), (5, 5, 7, 9): (144, 28, 2), (5, 5, 8, 8): (147, 26, 2),
        (6, 6, 7, 8): (129, 31, -5), (6, 6, 8, 9): (174, 36, -2), (6, 6, 8, 10): (202, 41, 0), (6, 7, 8, 10): (208, 41, 1),
        (6, 6, 9, 9): (202, 38, 0), (6, 7, 9, 9): (208, 38, 1), (6, 6, 9, 10): (230, 43, 2), (6, 6, 10, 10): (262, 45, 4),
        (6, 6, 8, 11): (238, 45, 4), (6, 7, 9, 11): (272, 47, 7), (6, 6, 10, 11): (298, 49, 8), (6, 6, 9, 12): (311, 54, 9),
    }
    for pm, want in listed.items():
        nodes, eqs, unk = blocks(pm)
        gens = mulder(pm)
        direct = (rank(dimension_rows(gens, pm[3])), equation_rank(gens, pm[0]))
        split = ", ".join(f"{u - e:+d}" for u, e in zip(unk, eqs))
        ok &= check(f"U{pm} (nodes, equations, gap), blocks V, E, F, I {split}",
                    (nodes, sum(eqs), sum(unk) - sum(eqs)), want)
        ok &= direct == (nodes, sum(eqs)) or check(f"U{pm} direct ranks", direct, (nodes, sum(eqs)))
    a = dimension_rows(plus_orbits(5, [(4, 1, 1), (3, 2, 1), (4, 2, 1), (4, 1, 1, 1), (4, 2, 1, 1), (3, 3, 1, 1)]), 8)
    b = dimension_rows(mulder((5, 5, 7, 8)), 8)
    ok &= check("F14: ranks of P5 + 6 orbits, of U(5,5,7,8) and of both together", (rank(a), rank(b), rank(a + b)), (123, 123, 123))
    alternating = [sum(len(set(lam)) == 4 for lam in partitions(d, 4)) for d in (11, 13)]
    ok &= check("F29: partitions of 11 and 13 into 4 distinct parts (0 allowed)", alternating, [6, 11])
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
