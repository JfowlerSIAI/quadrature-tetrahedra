"""Independent small exact checks of the solver's core algebra.

Runs in about a second, uses no search and does not touch results/. It guards the
foundational facts the whole search rests on:

  * the published ML2n15 weights sum to the element volume;
  * simplex_integral gives the exact moments it is built from;
  * dim U of the published spaces;
  * the exact number of invariant exactness equations (square systems for ML2n15 and
    ML3n32).

Run from the repository root with::

    python src/exact_checks.py
"""

import sys
from fractions import Fraction as F

sys.path.insert(0, "src")
from mlcore import Space, simplex_integral, invariant_equations, generators_from_spec
from mlsearch import parse_partitions

ok = True


def check(name, got, want):
    global ok
    good = got == want
    print(f"[{'OK ' if good else 'FAIL'}] {name}: got {got}" + ("" if good else f", want {want}"))
    ok = ok and good


# Published ML2n15 weights (BACKGROUND.md, volume 1/6) with orbit multiplicities 4/6/4/1 sum to 1/6.
w = {"V": F(17, 5040), "E2": F(2, 315), "F3": F(9, 560), "C": F(16, 315)}
mult = {"V": 4, "E2": 6, "F3": 4, "C": 1}
check("ML2n15 published weights sum (vol 1/6)", sum((w[k] * mult[k] for k in w), F(0)), F(1, 6))

# simplex_integral is the integral of prod x_i^e_i over the simplex, divided by its volume.
check("simplex_integral((),3)", simplex_integral((0, 0, 0, 0), 3), F(1))
check("simplex_integral(x0,3)", simplex_integral((1, 0, 0, 0), 3), F(1, 4))
check("simplex_integral(x0^2,3)", simplex_integral((2, 0, 0, 0), 3), F(1, 10))
check("simplex_integral(x0 x1,3)", simplex_integral((1, 1, 0, 0), 3), F(1, 20))

# dim U for the published spaces.
check("dim U(2,2,3,4) = 15", Space(3, pm=(2, 2, 3, 4)).dim, 15)

# Independent exactness-equation counts (exactness on U . P_{p-2}).
# ML2n15: 4 equations / 4 weights (square). ML3n32: 7 equations / 7 unknowns (square; matches
# BACKGROUND.md and FINDINGS F1). The "8" in F17 is the stiffness-rule equations, a different system.
for pm, q, want in [((2, 2, 3, 4), 0, 4), ((3, 3, 4, 5), 1, 7)]:
    _, rows = invariant_equations(Space(3, pm=pm), q, "new")
    check(f"#equations U{pm} q={q}", len(rows), want)

# ML3n32 recovered by a dimension scan over U(3,3,p2,p3); ML4n60 via the "extras" orbit format
# (P4 + face/interior monomial orbits -- a plain U(4,4,p2,p3) does not reach 60, consistent with F1).
print("dim-32 spaces U(3,3,p2,p3):",
      [(3, 3, p2, p3) for p2 in range(3, 8) for p3 in range(3, 10)
       if Space(3, pm=(3, 3, p2, p3)).dim == 32])
check("dim(P4 + extras) = 60",
      Space(3, gens=generators_from_spec(3, 4, parse_partitions(
          "3.1.1,2.2.1,2.1.1.1,3.1.1.1,2.2.1.1,4.1.1.1"))).dim, 60)

print("ALL OK" if ok else "FAILURES ABOVE")
sys.exit(0 if ok else 1)