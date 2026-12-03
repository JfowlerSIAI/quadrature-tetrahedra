# Findings

Confidence labels:
- **verified**: independently checked in this repository;
- **numerical**: float64 evidence without a certificate;
- **lead**: not yet checked.

## F1. The solver reproduces the published elements (verified)

The exact algebra (space dimensions, invariant equation counts) and the search reproduce:

- **Triangles:** degree 2 (7 nodes, vertex weight 1/20), degree 3 (12), degree 4 (18, two solutions), and degree 5 (30 nodes, 13 equations and 14 unknowns, a one-parameter family, matching Mulder 2022).
- **Tetrahedra:** ML2n15 (vertex weight 17/840 at volume 1, i.e. 17/5040 at volume 1/6, as published), ML3n32 (7 equations and 7 unknowns, unique), ML4n60 (the published orbit structure 4, 6, 12, 12, 12, 4, 4, 6), and ML4n61.

The 60-node degree-4 space is P4 plus the face orbits 3.1.1, 2.2.1, 2.1.1.1, plus the interior orbits 3.1.1.1, 2.2.1.1, and 4.1.1.1 or 2.2.2.1. These two choices give identical equations.

## F2. Degree-4 sweep: 60 nodes is the minimum within the sweep (numerical)

Sweep: P4 plus up to 2 face orbits (degrees 5–6) and up to 2 interior orbits (degrees 5–8), at most 66 nodes. That gives 502 distinct spaces and 11 tasks with at least as many unknowns as equations.

- Some 58-node spaces have patterns with 14 unknowns and 14 equations, but random starts plateau at residual² of about 1e-2.
- The sweep also found new 63- and 66-node degree-4 elements, which are of no practical interest next to ML4n60.
- Nonexistence below 60 is **not** proven.

## F3. Why degree 5 is hard: an equation deficit (verified exact counts)

All 9,684 distinct degree-5 spaces of the form P5 + ≤2 face orbits (degrees 6–8) + ≤2 interior orbits (degrees 6–9) have **fewer unknowns than equations** for every pattern that passes the character filter. The best gap is −1, at 108 nodes (equal to Mulder's U(5,5,7,7)).

Mulder's U(5,5,p2,p3) family:

| Space | Nodes | Equations | Best unknowns − equations |
|---|---:|---:|---:|
| U(5,5,6,7) | 88 | 21 | −3 |
| U(5,5,6,8) | 103 | 23 | −1 |
| U(5,5,7,7) | 108 | 22 | −1 |
| **U(5,5,7,8)** | **123** | **24** | **+1** |
| U(5,5,7,9) | 144 | 28 | +2 |
| U(5,5,8,8) | 147 | 26 | +2 |

This plausibly explains why earlier hand searches stopped at degree 4.

## F4. A degree-5 mass-lumped tetrahedron with 123 nodes (verified exactness; numerical convergence)

**Space:** U(5,5,7,8) = P5 + face bubbles x0x1x2·P4 + interior bubbles x0x1x2x3·P4. The face trace is the 30-node degree-5 triangle space.

**Pattern:**

| Part | Orbits | Nodes |
|---|---|---:|
| Vertices | V | 4 |
| Edges | 2 × E | 24 |
| Faces | 3 × F + 1 × F6 | 60 |
| Interior | C + I4 + I6 + 2 × I12 | 35 |

The pattern has 25 unknowns for 24 equations, so the solutions form a one-parameter family.

**Search:** variable projection plus LM from random starts in `src/patternrun.py`. 6,000 starts gave 30 exact solutions: 25 with a negative weight, 3 with a node outside its sub-simplex, and **2 valid**. The valid ones are in `results/elements/ML5n123-s1944.json` and `results/elements/ML5n123-s2434.json`. Their interior orbits coincide; only the boundary nodes differ.

**Independent checks (`src/verify.py`):**
- Exactness on the full, unsymmetrized U·P3 over all 123 nodes: max relative error 1.7e-15 and 2.4e-15.
- Unisolvence: Vandermonde ratio 1.6e-8 and 1.3e-8, better than random positions with the same pattern (median 9e-10).
- Face trace: unisolvent on the 30 face nodes.
- Every weight positive; the smallest barycentric coordinate is 0.063 and 0.037.

**Eigenvalue test (`src/fem_test.py`):** Laplacian on the unit cube with Dirichlet conditions, Kuhn mesh, exact stiffness, lumped mass. The degree-4 control converges at rates 5.37 and then 7.51 (theory 8).

| Element | N=1 rel. error | N=2 rel. error | Rate | λ_max·h² at N=2 |
|---|---:|---:|---:|---:|
| ML4n60 control | 5.2e-3 | 1.3e-4 | 5.37 | 3.98e5 |
| ML5n123-s1944 | 3.4e-3 | 5.7e-6 | **9.22** | **1.51e5** |
| ML5n123-s2434 | 3.4e-3 | 5.3e-6 | **9.33** | 1.27e6 |

The rates are consistent with the O(h^{2p}) = O(h^10) expected at degree 5. For s1944, λ_max·h² is lower than the degree-4 control's, so its time step is about 1.6× larger than that degree-4 element's. The N=3 runs were still pending when this was written.

**High precision (`src/hiprec.py`):** with the first edge parameter frozen to make the system square, Newton in 60-digit decimal arithmetic converges quadratically from s1944: max residual 1.8e-17, then 8.7e-30, then 9.3e-55. This is strong evidence of an exact real solution; it is not an interval certificate. The 50-digit values are in `results/elements/ML5n123-s1944-hiprec.json`.

**Novelty:** no degree-5 mass-lumped tetrahedron was found in the literature searched (see BACKGROUND.md). Cui et al. 2017, Mulder 2023 and Geevers' thesis have not been read in full, so this is not yet a novelty claim.

## Open

- N=3 (and N=4 if memory allows) to confirm the rate.
- Optimize along the one-parameter family: maximize CFL, i.e. minimize λ_max.
- Spaces below 123 nodes with gap ≥ 0 and larger orbit subsets (stage-1 run in progress).
- Interval-arithmetic certificate, since the high-precision Newton polish is done.
- A stiffness quadrature rule for the new element, as in Geevers 2019.
