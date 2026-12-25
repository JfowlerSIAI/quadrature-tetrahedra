# Plan

## Method

1. **Spaces.** Build U(p0, p1, p2, p3) from symmetrized barycentric generators, homogenized to one degree. Compute dim U and the face-trace dimension exactly with rational arithmetic.
2. **Equations.** Build W = U · P_{p−2}. Its symmetrization W^G lies in the span of the monomial symmetric functions m_λ, so the number of independent equations is rank(Sym W), computed exactly. Integrals of m_λ are exact rationals.
3. **Node patterns.** Enumerate orbit decompositions:
   - 4 vertices;
   - p − 1 nodes per edge, from orbits E(a) of size 12 and the midpoint of size 6;
   - per face, (face-trace dimension − 3 − 3(p−1)) nodes from face orbits F3, F(a) and F6(a,b);
   - the rest in the interior, from orbits of size 1, 4, 6, 12 and 24.
   Keep a pattern only if it has at least as many unknowns as equations. This is a search filter, not a proof: an overdetermined system can have solutions, so a skipped pattern is not excluded.
4. **Solve.** Use Levenberg–Marquardt with many random starts for each pattern. Accept a solution only if:
   - the residual is below 1e-13,
   - all weights are positive,
   - every node lies inside its own face, edge or interior,
   - the generalized Vandermonde of U at the nodes is unisolvent (full rank and reasonable conditioning).
5. **Rank solutions.** Rank survivors by node count, then by CFL estimate. The CFL estimate is the largest eigenvalue of M_lumped⁻¹ K on a single element with the boundary unconstrained, a proxy used only to compare elements.

## Validation before any new claim

- Triangles: degree 2 with 7 nodes, degree 3 with 12, degree 4 with 18, degree 5 with 30 (a one-parameter family under the new criterion).
- Tetrahedra: ML2n15 with exact weights, ML3n32, and ML4n60/61/65.

## Stages

1. Validation of the solver.
2. A sweep of degree-4 tetrahedron spaces and patterns, checking whether anything smaller than 60 nodes exists within the family.
3. Degree-5 spaces: p2 ∈ {6, 7, 8}, p3 ∈ {7, …, 10}; dimension and equation counts first, then pattern searches.
4. If degree 5 succeeds: certify with high precision (Newton in mpmath or interval arithmetic), measure CFL and dispersion, and write it up.

## Stop rules

- Stop a pattern when random starts plateau at residual ≥ 1e-6.
- Report "not found" as not found. Claim nonexistence only with an algebraic certificate (Gröbner basis or certified homotopy), never from random starts or an equation count alone.
