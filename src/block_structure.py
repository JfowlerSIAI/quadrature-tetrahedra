"""Independent check that the exactness equations decompose by sub-simplex (FINDINGS F3).

FINDINGS F3 states that the invariant exactness equations of U(p, p1, p2, p3) split, by how
deeply their symmetrized monomials vanish on the boundary, into a vertex, edge, face and
interior block, and that a block's equations involve only nodes at that depth or deeper. The
per-block equation counts are 1, P2(p1+p-4), P3(p2+p-5), P4(p3+p-6), where P_k(n) is the
number of partitions of n into at most k parts.

check_counts.py checks the *total* equation count against a direct rank but not this block
structure. This checks the structure directly and independently: a symmetrized moment m_lam
with k nonzero parts is nonzero only at nodes of depth >= k, so the number N_k of independent
equations whose monomials all have support >= k is

    N_k = (#rows) - rank( C restricted to columns lambda with support(lambda) < k ),

and the block counts are the increments N_1 - N_2, N_2 - N_3, N_3 - N_4, N_4. Ranks are
computed exactly over the rationals (Fraction elimination), so the counts are rigorous.

Run from the repository root with::

    python src/block_structure.py
"""

import sys
from fractions import Fraction as F

sys.path.insert(0, "src")
from mlcore import Space, invariant_equations
from check_counts import blocks, partitions

# spaces U(p, p1, p2, p3) from the block table in FINDINGS F3
SPACES = [
    (4, 5, 5, 5), (4, 5, 5, 6), (4, 5, 5, 7), (4, 5, 6, 6),
    (5, 5, 6, 7), (5, 5, 6, 8), (5, 5, 7, 7), (5, 5, 7, 8),
    (5, 6, 6, 8), (5, 6, 6, 9), (5, 6, 7, 7), (5, 6, 7, 8), (5, 7, 7, 8),
    (6, 6, 8, 10), (6, 6, 9, 11), (6, 6, 9, 12), (6, 7, 9, 11),
]


def support(lam):
    return sum(1 for x in lam if x)


def rational_rank(rows, ncols):
    """Exact rank over Q of rows given as {col: int}."""
    rows = [dict((c, F(v)) for c, v in r.items() if v) for r in rows]
    rank = 0
    for col in range(ncols):
        piv = next((i for i in range(rank, len(rows)) if rows[i].get(col)), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        pv = rows[rank][col]
        for i in range(len(rows)):
            if i != rank and rows[i].get(col):
                f = rows[i][col] / pv
                for c, v in list(rows[rank].items()):
                    rows[i][c] = rows[i].get(c, F(0)) - f * v
                    if rows[i][c] == 0:
                        del rows[i][c]
        rank += 1
    return rank


def equation_blocks(space, p):
    """Per-block equation counts [vertex, edge, face, interior] from the min-support filtration."""
    _, rows = invariant_equations(space, p - 2, "new")
    parts = sorted({lam for r in rows for lam in r})
    pidx = {lam: i for i, lam in enumerate(parts)}
    supp = [support(lam) for lam in parts]
    mat = [{pidx[lam]: c for lam, c in r.items()} for r in rows]
    nrows, ncols = len(rows), len(parts)
    N = {}
    for k in range(1, 6):
        bad = {i for i, s in enumerate(supp) if s < k}
        sub = [{c: v for c, v in row.items() if c in bad} for row in mat]
        N[k] = nrows - rational_rank(sub, ncols)
    return [N[1] - N[2], N[2] - N[3], N[3] - N[4], N[4]]


def main():
    ok = True
    print(f"{'space':16} {'total':>6} {'blocks V,E,F,I':18} {'F3 formula':16} result")
    for pm in SPACES:
        space = Space(3, pm=pm)
        blk = equation_blocks(space, pm[0])
        _, eqs, _ = blocks(pm)
        f3 = [1, len(partitions(pm[1] + pm[0] - 4, 2)),
              len(partitions(pm[2] + pm[0] - 5, 3)), len(partitions(pm[3] + pm[0] - 6, 4))]
        good = sum(blk) == sum(eqs) and blk == f3
        ok = ok and good
        print(f"U{str(pm):13} {sum(eqs):>6} {str(blk):18} {str(f3):16} {'OK' if good else 'FAIL'}")
    print("all equation blocks match F3 (independent exact-rank method)" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()