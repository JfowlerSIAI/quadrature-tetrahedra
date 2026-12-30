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

**Larger sweep** (`results/p5_stage1_big*`, 3,814 s on 22 workers): P5 + ≤3 face orbits (degrees 6–8) + ≤3 interior orbits (degrees 6–9), below 123 nodes. It gives 89,719 distinct spaces, 80,157 with character-compatible patterns.

| Best unknowns − equations | Spaces |
|---:|---:|
| +1 | 32 |
| 0 | 276 |
| −1 | 1,253 |

The smallest spaces with a gap of at least 0 have **104 nodes**: face count 12 per face (a 27-node face trace), interior 28, 24 equations and 24 unknowns, pattern V, 2E, 4F, 4I4, I12. Stage 2 runs the solver on these 313 tasks.

**What the gap shows, and what it does not (verified exact counts).** The gap is a search filter, not a proof. An overdetermined polynomial system can be consistent, so a negative gap does not exclude an element: spaces skipped for it were not solved, and they are not excluded.

The total also hides where a deficit lies. A function in U·P_{p−2} that vanishes on the boundary involves only the interior nodes, one that vanishes on the edges only the face and interior nodes, and so on. So the equations split into a vertex, an edge, a face and an interior block, and each block involves only its own nodes and those further inside. For U(p, p1, p2, p3) with p ≤ p1 ≤ p2 ≤ p3 the blocks have 1, P₂(p1+p−4), P₃(p2+p−5) and P₄(p3+p−6) equations, where P_k(n) is the number of partitions of n into at most k parts. Unknowns − equations by block, for the spaces with gap 0 or 1 that were searched with p1 > p, and for U(5,5,7,8):

| Space | Gap | Vertex, edge, face, interior | Exact solutions found |
|---|---:|---|---:|
| U(4,5,5,5), U(4,5,5,6) | 0 | 0, +1, 0, −1 | 0 |
| U(4,5,6,6), U(4,6,6,6) | +1 | 0, +1, +1, −1 | 0 |
| U(5,6,7,7), U(5,7,7,7) | 0 | 0, +1, +1, −2 | 0 |
| U(5,6,6,8) | 0 | 0, +1, −1, 0 | 0 |
| U(6,7,8,10) | +1 | 0, +1, 0, 0 | 0 |
| U(5,6,6,9) | +1 | 0, +1, −1, +1 | 10 (F16) |
| U(5,5,7,8) | +1 | 0, 0, +1, 0 | 155 (F4) |

Seven of the eight spaces without solutions are short of unknowns in the interior or the face block, whatever the total says. `python src/check_counts.py` recomputes these counts. Six of the eight, those with p3 ≤ p + 2, are now proven to have no element (F38).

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

**More solutions:** 20,000 further starts gave 125 exact and 20 more valid solutions, 21 distinct valid ones in total. They are ranked by the time-step measure in `results/p5_U5578_cfl_N1.json`. The best is s27112.

**Eigenvalue test (`src/fem_test.py --hp`):** Laplacian on the unit cube with Dirichlet conditions, Kuhn mesh with N³ cubes, exact stiffness, lumped mass, exact λ1 = 3π².

The reference-element matrices must be computed in high precision (`--hp`, 40-digit decimal). In float64 the monomial Vandermonde (cond ≈ 1e8) leaves a relative error of about 1e-8 in the matrices. That error put a false floor at about 1e-6 in the N=3 eigenvalue: the float runs showed rate 3.2, falsely suggesting lost accuracy. The DOF counts were checked to match the mesh exactly, and the eigen-residual is 4e-11.

| Element | N=1 rel. error | N=2 | N=3 | Rates | λ_max·h² (N=2) |
|---|---:|---:|---:|---|---:|
| ML4n60 (control) | 5.23e-3 | 1.25e-4 | 5.86e-6 | 5.39, 7.55 (theory 8) | 7.40e3 |
| ML5n123-s1944 | 3.42e-3 | 5.35e-6 | 1.13e-7 | **9.32, 9.50** (theory 10) | 1.51e5 |
| ML5n123-s27112 | 3.42e-3 | 5.20e-6 | 1.10e-7 | **9.36, 9.51** | 4.06e4 |
| Consistent mass, s1944 nodes, U(5,5,7,8) | 2.39e-3 | 4.62e-6 | | 9.02 | 6.78e3 |

The rates match O(h^{2p}) = O(h^10) at degree 5.

The time step is not yet competitive. The best degree-5 solution has λ_max·h² about 6× that of consistent mass, and about 5× that of ML4n60 with its better space (F5).

**High precision (`src/hiprec.py`):** with the first edge parameter frozen to make the system square, Newton in 60-digit decimal arithmetic converges quadratically:
- from s1944: max residual 1.8e-17, then 8.7e-30, then 9.3e-55;
- from s27112: 7.1e-18, then 6.0e-30, then 4.4e-55.

This is strong evidence of an exact real solution; it is not an interval certificate. The 50-digit values are in `results/elements/ML5n123-*-hiprec.json`.

**Novelty:** no degree-5 mass-lumped tetrahedron was found in the literature searched (see BACKGROUND.md). Cui et al. 2017 (tetrahedra to degree 3) and Mulder 2023 (to degree 4) have now been read in full. Geevers' thesis is still unread, so this is not yet a novelty claim.

The pattern found is the regular uniform-grid pattern of U(5,5,7,8) (face 3F + F6, interior C + I4 + I6 + 2×I12), as Mulder 2023 Thm 4 requires; it is the only admissible pattern for this space.

## F5. The choice of space changes the time step by 50× at fixed nodes (verified)

For ML4n60, two spaces give identical invariant accuracy equations, so they admit the same single valid node and weight set: 3000 starts gave 49 valid hits, all the same solution. The two spaces are P4 + face orbits + interior orbit **4.1.1.1** and the same with interior orbit **2.2.2.1**. Their stiffness matrices differ:

| Interior orbit | λ_max·h² (N=2) | λ_max·h² (N=3) | λ1 rel. error at N=1, 2, 3 |
|---|---:|---:|---|
| 4.1.1.1 | 3.98e5 | 4.23e5 | 5.2e-3, 1.3e-4, 5.9e-6 |
| 2.2.2.1 | 7.40e3 | 7.88e3 | 5.2e-3, 1.3e-4, 5.9e-6 |

Accuracy is identical, but the stable time step is 7.3× larger with 2.2.2.1. For calibration, ML2n15 and ML3n32 have λ_max below consistent mass (157.8 against 721.6, and 486.9 against 1415.7), as a good lumped element should. The space is therefore a design variable alongside the nodes.

At degree 5, no single orbit swap of U(5,5,7,8) preserves the equation span (`results/scratch_spacevariants.py`). Broader space variants remain to be searched.

## F6. Optimizing along the 123-node family gains little (numerical)

`src/family_scan.py` traced the solution curve through s27112, stepping the first edge parameter and correcting with Newton. The curve stays valid for t ∈ [0.364, 0.500]. At t = 0.5 an edge node reaches the edge midpoint, and at the low end Newton fails.

λ_max·h² on the N=1 mesh has a minimum of 2.85e4 at t = 0.4216, against 3.0e4 at s27112 and 6.5e3 for consistent mass. It blows up near t = 0.5. The curve is in `results/p5_family_s27112.json`. Node positions are therefore not the bottleneck for the time step; the space is (F5).

## F7. A 115-node degree-5 element (verified exactness; numerical convergence)

Stage 2 ran 313 tasks with 300 starts each (1,905 s on 22 workers). Exactly one task produced a valid element.

**Space:** P5 + face orbits 4.1.1, 3.2.1, 3.3.1 + interior orbits 4.1.1.1, 4.2.1.1, 3.2.2.1, dimension 115. The face trace has dimension 28 (13 face-interior nodes per face).

**Pattern:**

| Part | Orbits | Nodes |
|---|---|---:|
| Vertices | V | 4 |
| Edges | 2 × E | 24 |
| Faces | F3 + 2 × F + F6 | 52 |
| Interior | C + I4 + I6 + 2 × I12 | 35 |

The system is square, with 24 unknowns and 24 equations. The interior nodes and weights are identical to those of the 123-node element; the files are `results/elements/ML5n115.json` and `results/p5_n115.jsonl`.

**Checks:**
- Exactness on the full U·P3: relative error 1.6e-15.
- Unisolvence ratio 6.9e-8, against a random same-pattern median of 2.1e-9.
- Face trace unisolvent; all weights positive, the smallest 1.22e-4 (×n = 0.014).
- Smallest positive barycentric coordinate 0.063; nodes at least 0.10 apart.
- 60-digit Newton converges quadratically: 2.8e-17, then 1.2e-29, then 1.5e-53.

**Eigenvalue test (hp):** relative error 3.63e-3 at N=1, 5.19e-6 at N=2 and 1.09e-7 at N=3, rates **9.45 and 9.54**. λ_max·h² at N=2 is 7.7e4, against 6.65e3 for consistent mass and 4.1e4 for the best 123-node solution.

**Smaller node counts tried:**
- 109 nodes, 5,000 starts: 3 distinct exact solutions, all with negative weights.
- 113 nodes, two spaces with 5,000 starts each: 6 distinct exact solutions, all with negative weights.
- 104–110 nodes: no exact solutions in 300 starts. A first 1,500-start rerun (`results/p5_below115_stage2b_aborted.*`) was stopped after 65 of 110 tasks so the faster solver could be used.
- Complete rerun on the faster solver (`results/p5_below115_stage2b.*`): all 110 tasks from 104 to 113 nodes, 1,500 starts each, 204 s on 22 workers. **No valid element.** Exact solutions appear only at 109 nodes (4 tasks) and 113 nodes (4 tasks), and every one has a negative weight (31 rejections).

  Best residual² by node count elsewhere: 104: 5e-5, 106: 5e-6, 108: 2e-6, 110: 4e-6, 111: 3e-9, 112: 2e-6. Under the stop rule these plateaus suggest no solutions; 111 nodes is the closest call. Within this family and search, **115 nodes is the smallest degree-5 element found**. That is not a nonexistence proof.
- 111-node push (`src/pushrun.py`, `results/p5_n111_push.jsonl`). All six tasks share the pattern V, 2E, 4F, C, I4, I6, 2 I12 (24 equations, 24 unknowns).
  - The space with face orbits 2.2.2, 3.2.2, 4.2.2 and interior orbits 2.2.1.1, 4.2.1.1, 3.2.2.1 got 50,000 starts. It reaches exact solutions (residual² 1e-30), but all 41 have a negative weight.
  - The other five spaces got 20,000 starts each. All five stall at the same residual², 7.1662e-7, with no exact solution. That points to a shared local minimum rather than a solution the search missed.
  - **No valid 111-node element.**

## F8. Per-block pattern filter (verified)

Mulder 2023 Thm 1: unisolvence holds iff each sub-simplex block of the Vandermonde is nonsingular. The old filter in `enumerate_patterns` compared only whole-element S4 characters. Face orbits share stabilizers with interior orbits (F3~I4, F~I12, F6~I24), so a pattern could trade an F6 face orbit for an interior I24 and pass. The filter now also matches the S3 character of the face trace space against the nodes on one face.

Re-applied to past runs: 5 of 313 stage-2 tasks below 123 nodes are dropped (all 121-node patterns with I24 in place of F6; none had solutions). All 110 tasks below 115 nodes pass, so the negative results there stand. ML5n123 and ML5n115 are still accepted, each as the only pattern of its space.

## F9. Optimizing the space gives a 1.47x larger time step at degree 5 (verified)

The nodes and weights of ML5n123-s27112 are kept fixed. With them fixed, exactness Q(u q) = ∫u q for all q ∈ P3 is linear in u, so the space U is redesigned (`src/spaceopt.py`).

**What may change:**
- Interior bubbles: chosen per S4 irrep, in the multiplicities the interior nodes require, from admissible bubbles b·P_k with k ≤ 5.
- Face-function lifts: each gets an admissible correction (bubbles plus functions on its own face), invariant under the stabilizer of the lift.

**Constraints:** the corrections must preserve every linear relation among P5 and the lift images, both in the volume and in the face trace. So dim U stays 123, the face trace stays 30-dimensional, and P5 stays in U.

**Objective:** the largest eigenvalue of M⁻¹K over Bloch phases {0, π}³ on the periodic N=1 Kuhn mesh. This tracks the mesh λ_max·h² to within about 5%. Baselines:

| Element | Bloch λ_max·h² |
|---|---:|
| ML2n15 | 162 |
| ML3n32 | 506 |
| ML4n60 (good space) | 8.3e3 |
| ML5n123-s27112 | 4.20e4 |
| ML5n115 | 8.56e4 |

**Search:** evolution strategy, 152 parameters after the constraints, 600 generations (`results/spaceopt_bloch_n123_k5.*`).

**Verified result (`src/verify_space.py`, L2-orthonormal basis, nodal condition number 37):**
- P5 in U: residual 1.6e-14.
- Exactness on U·P3: relative error 1.5e-15.
- Face trace: dimension 30 on 30 face nodes.

| Space | Bloch | N=2 λ_max·h² | λ1 error at N=1, 2, 3 | Rates |
|---|---:|---:|---|---|
| Original U(5,5,7,8) | 4.20e4 | 4.06e4 | 3.42e-3, 5.20e-6, 1.10e-7 | 9.36, 9.51 |
| Optimized | **1.79e4** | **1.87e4** | 4.55e-3, 6.82e-6, 1.43e-7 | 9.38, 9.52 |

The stable time step grows by √(40591/18665) ≈ **1.47**, at the cost of an error constant about 30% larger.

**Bug fixed: the optimizer's checkpoints (GitHub issue 17, fix in PR 18, @JfowlerSIAI).** `spaceopt.evolve` rebuilt its best point with the step size of the next generation, so a logged or checkpointed score could belong to a slightly different space. The driver re-evaluated every final point, so final outputs were never affected. `src/spaceopt_rescore.py` recomputes the objective from the stored space rows (`results/spaceopt_rescore.log`; files without rows, including this run's, are not covered):
- Final outputs reproduce their recorded score, to 0.2% or better (float noise of the score objective at ML5n156a).
- Checkpoints differ by at most 0.32% (F29's ML5n129q-R run at generation 280), except the ML6n298 kmax 8 score run of F32, where the stored spaces score 0.4–1.6% worse than logged. That includes float noise: the same rows vary by up to 0.9% with the BLAS thread count.
- No conclusion depends on these. The rate scores, meshes and certificates of F24–F32 were all computed from the stored rows.
- The searches themselves may have returned a point slightly worse than the best one they sampled.

**Caveats:**
- A first attempt that let face corrections change the trace dimension broke conformity: dimension 31 on 30 face nodes, convergence rate 7. The relation constraints prevent this.
- The optimized space is defined by floating-point coefficients (`space_rows_homog_D`). It is not yet a clean, closed-form space.

## F10. Rigorous existence certificates for the degree-5 elements (proven)

**Exactness, positivity, interiority (`src/certify.py`):** a Krawczyk test on the invariant exactness equations in exact rational interval arithmetic. Interval endpoints are rounded outward to a 2⁻³⁰⁰ grid; floats are used only to choose the preconditioner. The box is the 50-digit point from `hiprec.py` ± 1e-30 in every free unknown. For the 123-node family, the first edge parameter is held at its stored value.

**Unisolvence (`src/certify_uni.py`):** with R an approximate inverse of V(y) taken exactly as rationals, ‖I − R·V(X)‖∞ < 1 over the interval generalized Vandermonde V(X) of the same box. This is proven for U and for the face trace on one face's nodes.

| Element | K(X) ⊂ int X | max offset of K(X) from the centre, / r | Proven min weight | ‖I−RV‖ (U) | ‖I−RV‖ (face) |
|---|---|---:|---:|---:|---:|
| ML5n115 | yes | 1.3e-10 | ≥ 1.2237e-4 | 1.4e-9 | 2.1e-12 |
| ML5n123-s27112 | yes | 5.9e-11 | ≥ 9.385e-5 | 4.3e-9 | 1.3e-11 |
| ML5n123-s1944 | yes | 6.2e-11 | ≥ 7.721e-5 | 4.3e-9 | 1.6e-11 |

In every box, all non-structural barycentric coordinates are proven positive.

**Negative control:** with the centre shifted by 5e-30 in one parameter, so that the true solution lies outside the box, the test fails (offset 28 r).

**Conclusion:** each element provably exists. There is an exact solution of the Geevers accuracy equations within 1e-30 of the stored digits, with strictly positive weights, interior nodes, and a nodal basis on both the element and the face trace. For ML5n115 it is the only solution in the box. For the two 123-node elements it is the only one with the first edge parameter held at its stored value: they have 24 independent equations in 25 unknowns, so nearby values of that parameter give other exact solutions within the same distance. Certificates are in `results/elements/*-certificate.json`.

## F11. The stiffness quadrature for ML5n115 is just a full degree-11 rule (verified exact count)

Geevers 2019 and Mulder 2026 require the stiffness rule to be exact on P_{p−1}·∇U and spurious-free. For ML5n115, ∇U has degree ≤ 7, so the products have degree ≤ 11. Their symmetrization spans **27** invariant equations, exactly as many as all of P11. Unlike at degree 2–4, there is no saving over a general symmetric degree-11 rule. Any published positive-interior degree-11 tetrahedral rule therefore works (Jaśkowiec–Sukumar, or the Cubature Atlas, whose degree-11 PI record is 91 points), after checking spurious-freeness: ∇u = 0 at all points only for constant u ∈ U. A dedicated search would not beat those tables.

## F10. The optimized 115-node element has a time step comparable to degree 4 (verified)

The F9 procedure was applied to ML5n115 (`results/spaceopt_bloch_n115_k5.*`). This element has much more freedom: rank(P5 + lifts) is 90, and only 7 of the 35 interior bubble dimensions are forced, against 20 for the 123-node element. That leaves 107 lift parameters after 38 relations.

**Verified (`results/verify_spaceopt_n115_k5.log`, nodal condition number 32):**
- P5 in U: residual 2.1e-13.
- Exactness on U·P3: relative error 3.1e-15.
- Face trace: dimension 28 on 28 face nodes.

| Element | Nodes | Bloch | N=2 λ_max·h² | λ1 error at N=1, 2, 3 | Rates |
|---|---:|---:|---:|---|---|
| ML5n115, original space | 115 | 8.56e4 | 7.71e4 | 3.63e-3, 5.19e-6, 1.09e-7 | 9.45, 9.54 |
| **ML5n115, optimized** | 115 | **8.74e3** | **8.68e3** | 5.46e-3, 8.08e-6, 1.69e-7 | 9.40, 9.54 |
| ML5n123, optimized (F9) | 123 | 1.79e4 | 1.87e4 | 4.55e-3, 6.82e-6, 1.43e-7 | 9.38, 9.52 |
| ML4n60, good space (degree 4) | 60 | 8.26e3 | 7.40e3 | 5.23e-3, 1.25e-4, 5.86e-6 | 5.39, 7.55 |

Relative to the original space, the stable time step is **3.0× larger**. It is 1.47× larger than the optimized 123-node element, with 8 fewer nodes, and within about 8% of the degree-4 element (√(8676/7403) ≈ 1.08). The error constant is about 55% larger than the original space's. At N=3 the error is 35× smaller than the degree-4 element's.

The space is still floating-point coefficients, not a closed form.

## F12. Cost at equal accuracy: degree 5 does not yet beat degree 4 (numerical)

`src/cost_compare.py` measures the worst relative error over the 11 lowest Dirichlet eigenvalues of the unit cube (up to mode (2,2,2), λ = 12π², index-matched). Matrices are sparse and the reference matrices are computed in high precision. The cost model for explicit time stepping to a fixed time is (#elements × nodes²) × √λ_max. λ_max·h² is flat in N for every element (ML3 about 500, ML4 about 8.2e3, ML5n123 about 4.2e4, ML5n115 about 8.4e4), so these meshes are in the asymptotic regime.

| Element | N | DOFs | Max error | Cost |
|---|---:|---:|---:|---:|
| ML3n32 | 6 | 17,659 | 2.4e-4 | 1.8e8 |
| ML3n32 | 8 | 40,969 | 4.3e-5 | 5.7e8 |
| ML4n60 (2.2.2.1 space) | 4 | 12,497 | 1.2e-4 | 5.0e8 |
| ML4n60 | 5 | 23,961 | 2.2e-5 | 1.2e9 |
| ML4n60 | 6 | 40,897 | 5.5e-6 | 2.6e9 |
| ML5n123-s27112 | 3 | 12,520 | 6.6e-5 | 1.5e9 |
| ML5n123-s27112 | 4 | 28,941 | 5.1e-6 | 4.8e9 |
| ML5n123-s27112 | 5 | 55,676 | 6.3e-7 | 1.2e10 |
| ML5n115 | 5 | 52,376 | 6.2e-7 | 1.4e10 |

Observed cost ∝ error^−0.53 for degree 4 and error^−0.43 for degree 5; the theory for this cost model is error^−4/(2p): 0.5 and 0.4.

| At error | Degree 4 | Degree 5 | Degree-5 cost / degree-4 cost |
|---|---:|---:|---:|
| 5e-6 | 2.6e9 | 4.8e9 | about 1.8× |
| 1e-6 | about 6.3e9 | about 9.6e9 | about 1.5× |

Extrapolating, degree 5 breaks even near an error of 1e-8 with the s27112 space. With the 1.47× larger time step from the optimized space (F9) it breaks even near 1e-6. ML5n115 has fewer nodes but costs more than ML5n123, because its λ_max is twice as large.

As a check against the literature, degree 3 is cheaper than degree 4 at moderate accuracy (about 5.7e8 against about 9e8 at an error of 4e-5), as Geevers et al. reported.

**Consequence:** the practical value of the degree-5 elements depends on improving λ_max, through the space (F9) or other patterns, and on applications that need errors of 1e-6 or below. Results: `results/cost_ML{3,4,5}.json`. **Superseded by F16:** the edge-enriched ML5n129 lowers the error constant about 11× and moves the break-even with degree 4 to about 5e-6.

## F13. Degree 6: exact solutions exist, none with positive weights yet (numerical)

Equation and unknown counts for Mulder's U(6,6,p2,p3) family (exact):

| Space | Nodes | Equations | Best unknowns − equations |
|---|---:|---:|---:|
| U(6,6,7,8) | 129 | 31 | −5 |
| U(6,6,8,9) | 174 | 36 | −2 |
| U(6,6,8,10) | 202 | 41 | 0 |
| U(6,6,9,9) | 202 | 38 | 0 |
| U(6,6,9,10) | 230 | 43 | +2 |
| U(6,6,8,11) | 238 | 45 | +4 |
| U(6,6,10,10) | 262 | 45 | +4 |
| U(6,6,9,11) | 266 | 47 | +6 |

Searched with `src/pushrun.py` (fast solver, positivity penalty), results in `results/p6_push.jsonl`:

| Space | Starts | Outcome |
|---|---:|---|
| U(6,6,8,10) | 40,000 + 10,000 (5,000 iterations) | best residual² 2e-10, no exact solution |
| U(6,6,9,9) | 40,000 | best 1.2e-7, no exact solution |
| U(6,6,9,10) | 40,000 | best 3.3e-9, no exact solution |
| U(6,6,10,10) | 20,000 | best 7.9e-9, no exact solution |
| U(6,6,8,11) | 100,000 | **11 exact solutions, all with a negative weight** |
| U(6,6,9,11) | 100,000 | **24 exact solutions, all with a negative weight** |

The accuracy equations are solvable at degree 6 within this family, but no positive-weight element has been found. At about one exact hit per 5,000 starts, random starts are an inefficient way to explore the 4- to 6-dimensional solution families for positivity. **Continuation toward positivity.** 14 exact solutions were collected with 60,000 more starts per space (`src/maxmin.py`). Each was then pushed along its solution family:
- by projected ascent on a soft minimum of the margins, n·w and nonstructural barycentric coordinates;
- then by a trust-region LP on the tangent space (`src/maxmin_lp.py`).

Margins improved in some cases (for example −329 to −13, −3.4 to −0.27, −1.53 to −0.16), but every solution stalls at a negative local maximum of its worst margin. **No positive-weight degree-6 element.** Results: `results/p6_maxmin*_669{10,11}*.json`. **Smaller spaces by removing monomial orbits (`src/downward.py`): degenerate.** Removing arbitrary orbits from four degree-6 Mulder spaces gave 4,133 candidates but only 8 distinct spaces; removing top-degree orbits gave 34,336 candidates but only 6. The face level of U(pm) contains support-4 monomials of degree p2, and these, multiplied by (Σx)^k = 1, regenerate most interior functions. A single removed orbit is almost always still in the span. Smaller spaces must instead be built from admissible bubble multipliers, as in F9. The one new space found is a 229-node variant with gap +2.

**Larger spaces:** U(6,6,8,12) (283 nodes, gap +7), U(6,6,10,11) (298, +8), U(6,6,9,12) (311, +9), U(6,6,11,11) (334, +10) and U(6,6,10,12) (343, +11). Collection plus soft-min continuation on the first three (30,000 starts each): U(6,6,8,12) gave 12 exact solutions, U(6,6,10,11) gave 7 and U(6,6,9,12) gave 39. **None has positive weights.** The best worst-margins after continuation were −0.0019 (U(6,6,9,12), solution 30), −0.054 (U(6,6,8,12), solution 3) and −0.20 and −0.34. More free parameters bring margins closer to zero, but the solution yield is low (≈1 exact solution per 800–4,000 starts) and the 311-node run took 56 minutes. Results: `results/p6_maxmin_{66812,661011,66912}.json`.

## F14. No new degree-5 elements between 123 and 140 nodes (numerical)

Stage 1 over P5 + ≤3 face orbits (degrees 6–8) + ≤3 interior orbits (degrees 6–9), 123–140 nodes, gives 42,478 distinct spaces and 1,133 tasks with at least as many unknowns as equations (4,522 s). Stage 2 ran 300 starts per task (1,311 s, 12 workers) and found **no valid element**. Exact solutions appeared in only 3 tasks (two at 123 nodes, one at 133), all with negative weights. U(5,5,7,8) is one of these spaces: P5 + 4.1.1, 3.2.1, 4.2.1 + 4.1.1.1, 4.2.1.1, 3.3.1.1 has the same span (exact rank 123 for each and for both together). Its 300 starts gave one exact solution, with a negative weight, so stage 2 missed ML5n123. F4 found 22 valid solutions there in 26,000 starts, about one per 1,200, so 300 starts miss them about 3 times in 4. "No valid element" is weak evidence at this number of starts. The search for a degree-5 element with a smaller λ_max through other node sets found nothing; improving the space (F9) remains the lever. Results: `results/p5_123_140_stage2*`, `results/p5_stage1_123_140*`.

## F15. A degree-6 mass-lumped tetrahedron with 311 nodes (proven existence and unisolvence)

**ML6n311** is in Mulder's U(6,6,9,12), with pattern V, E2, 2E, F3, 3F, 3F6, C, 2I4, 2I6, 8I12, 2I24. It has 54 invariant equations and 63 unknowns, so the solution family is 9-dimensional.

**How it was found.** `src/maxmin.py` (seed0 950000, solution 30) gave an exact solution whose only negative margin was the vertex weight, at about −6e-6. `maxmin_lp.lp_push` with a trust radius of 0.01 then reached a minimum margin of +0.0077. The default radius of 0.05 had stalled.

**Checks:**

- **Independent** (`verify.py`, `results/p6_ML6n311.jsonl` seed 30): exactness on U⊗P_4 to 1.6e-15; minimum weight 2.46e-5; minimum barycentric coordinate 0.016; minimum node distance 0.029.
- **Rigorous** (`hiprec.py`, `certify.py`, `certify_uni.py`): Krawczyk passes with radius 1e-30 and 9 frozen parameters. The minimum weight is proven ≥ 2.463e-5 and all non-structural coordinates are proven > 0. Unisolvence is proven for U (‖I−RV‖∞ ≤ 9.5e-3) and for the 46-dimensional face trace (≤ 1.8e-8).

**Eigenvalue test (hp):** λ1 relative error 4.99e-5 at N=1 and 9.89e-8 at N=2, a rate of 8.98.

**Time step:** this first point is unusable, with reference λ_max = 4.3e9 and λ_max·h² = 3.8e9 at N=1. Moving along the family to widen the margins (`src/p6_widen.py`) lowers it quickly, to 2.6e6 after 50 LP steps. See the follow-up below.

As far as the prior-art check in BACKGROUND.md goes, this is the first degree-6 mass-lumped tetrahedron; published 3D elements stop at degree 4.

Files: `results/elements/ML6n311{,-hiprec,-certificate,-unisolvence-certificate}.json`.

**Follow-up: λ_max along the family (ML6n311b).** The top eigenvector of the first point sits on a face orbit (F6) close to the edges, next to a light edge orbit. Widening all margins does not control λ_max: it swung between 2.6e6 and 1.7e11 while the minimum margin barely moved.

- **Gradient descent** in the 9-dimensional tangent space (`src/p6_lmax.py`, margins ≥ 0.005) stalls at 1.04e8. The top eigenvalues come in near-degenerate pairs, so λ_max is non-smooth.
- **Simulated annealing** (`src/p6_anneal.py`, 12 walkers × 800 steps) reached a reference λ_max of **3.5e5**, a 12,000× reduction.

The resulting element **ML6n311b** is also proven:

- **Krawczyk:** passes; minimum weight ≥ 2.522e-5; all coordinates > 0.
- **Unisolvence:** proven for U (≤ 4.5e-4) and for the face trace (≤ 3.4e-9).
- **Nodes:** minimum barycentric coordinate 0.023; minimum node distance 0.044.

**Eigenvalue test (hp):** λ1 error 3.15e-5 at N=1 and 9.44e-8 at N=2, a rate of 8.38. λ_max·h² = 2.48e5 at N=1, against about 8.4e4 for ML5n115 and 8.2e3 for ML4. The time step is therefore about 1.7× smaller than ML5n115's.

**Cost (F12 method, worst error over the 11 lowest modes):**

| Element | N | Error | Cost |
|---|---|---|---|
| ML6n311b | 1 | 8.4e-3 | 2.9e8 |
| ML6n311b | 2 | 5.9e-5 | 4.8e9 |
| ML5n123-s27112 | 3 | 6.6e-5 | 1.5e9 |
| ML4n60-space2221 | 4–5 | ~5e-5 (interpolated) | ~9e8 |

At an error of about 6e-5, ML6n311b is about 3× costlier than degree 5 and about 5× costlier than degree 4. The observed rate of the worst mode between N=1 and N=2 is only 7.2. Extrapolating that rate to N=3 gives about 3e-6 at a cost of 2.5e10, still worse than ML5n123 at N=5 (6.3e-7 at 1.2e10). At this stage degree 6 is a proof of existence, not a practical gain. Making it worthwhile needs a smaller node count or a much smaller λ_max (space optimization as in F9). Results: `results/cost_ML6n311b.json`.

Files: `results/elements/ML6n311b*.json`, `results/p6_ML6n311b.jsonl`, `results/p6_ML6n311_anneal.json`.

**Space optimization (F9 method) does not help degree 6.** Applied to ML6n311b with nodes and weights fixed:

- **kmax = 9** (pool b·P_9): 2,093 parameters. Random admissible spaces start at 4.4e5 or worse, and the evolution strategy reached 3.39e5 after generation 0, still worse than the element's own space. The first run also crashed. Every worker's `Setup` did a full SVD of a 53,550 × 996 matrix and allocated a 21 GB U; `src/spaceopt.py` now uses the thin SVD, which gives the same V when rows ≥ cols.
- **kmax = 8:** the interior is pinned to the original b·P_8, since the pool dimension equals the 165 interior nodes. That leaves the 574 face-lift corrections, starting from the original space (Bloch 2.78e5), with `src/p6_spaceopt.py` (FD gradient, Lanczos top eigenvalue, 0.5 s per evaluation). The gradient is about 1e-3, and neither the ES nor the line search finds any improvement.

**Reason:** the top mode of ML6n311b is 72% on face nodes (orbits F#7, F6#8, F6#9), 10% on vertices, 9% on edges and only 8% interior. λ_max is set by the 46-dimensional face trace and the face node set. Interior and lift changes that preserve conformity cannot change either. A better degree-6 time step therefore needs a different face space, which means a new face level p2 or face-bubble design and a new node solve. Logs: `results/spaceopt_bloch_n311_k{8,9}.log`.

**A different face space: ML6n298 in U(6,6,10,11) (proven).** Since λ_max is set by the face space, I looked for positive solutions with p2 ≠ 9.

1. **Fine LP push on all 78 saved exact degree-6 solutions** (`src/p6_lp_all.py`, radius 0.01): only ML6n311's solution 30 becomes positive. Near-misses: U(6,6,9,12) #0 −0.031 and #18 −0.040; U(6,6,10,11) #3 −0.036 and #5 −0.093.
2. **Simulated annealing on the minimum margin** (`src/p6_anneal_margin.py`, 12 walkers each): 16 of 48 walks become positive, covering all four near-miss families. Fifteen of them were rejected only because an E-orbit parameter t > 1/2; that is the same point set as 1−t, so it needs canonicalizing, not rejection.
3. **λ_max annealing** (`src/p6_anneal.py`, single-threaded BLAS; minutes instead of hours): best reference λ_max per family was 2.78e5 for U(6,6,10,11) #5, 1.65e6 for U(6,6,9,12) #0, 2.31e6 for #18, and 4.0e7 for U(6,6,10,11) #3. A longer run on #5 (12 × 1,600 steps) reached **2.52e5**, with all walkers between 2.52e5 and 2.70e5.

**ML6n298** has pattern V, E2, 2E, 4F, 4F6, 3I4, 7I12, I24; 49 equations and 57 unknowns. It is proven:

- **Krawczyk:** passes; minimum weight ≥ 2.958e-5; all coordinates > 0.
- **Unisolvence:** U (≤ 2.2e-5) and the 54-dimensional face trace (≤ 2.0e-8).
- **Independent checks:** exactness to 1.5e-15; unisolvence ratio 8.5e-12 (ML6n311b: 4.7e-13); minimum node distance 0.055.

| Element | Nodes | Ref. λ_max | λ_max·h² (N=1) | λ1 error at N=1, 2 | Rate | Cost at ~5e-5 |
|---|---:|---:|---:|---|---:|---:|
| ML6n311b | 311 | 3.50e5 | 2.48e5 | 3.15e-5, 9.44e-8 | 8.38 | 4.8e9 (5.9e-5) |
| **ML6n298** | 298 | **2.52e5** | **1.70e5** | 5.14e-5, 7.61e-8 | **9.40** | **3.9e9** (5.1e-5) |
| ML5n123-s27112 | 123 | | 4.2e4 | | | 1.5e9 (6.6e-5) |

The time step is 1.21× larger than ML6n311b's, with 13 fewer nodes, and the cost is about 20% lower. Degree 6 is still about 2.6× costlier than degree 5 at this error.

Files: `results/elements/ML6n298*.json`, `results/p6_ML6n298.jsonl`, `results/p6_anneal_margin.*`, `results/p6_anneal_lmax_*`, `results/p6_lp_fine_all.*`, `results/cost_ML6n298.json`.

**Face level p2 = 8 and p2 = 11: ML6n283 and ML6n238 (both proven).** I searched the spaces U(6,6,8,10), U(6,6,8,11), U(6,6,8,12) and U(6,6,11,11) for exact solutions with `src/maxmin.py`, then annealed the margins of the best 6 solutions per result file (8 walkers each) with `src/p6_anneal_margin.py`. A NaN in `lstsq` crashed the first run; walkers now treat a failed correction as a rejected step.

- **U(6,6,8,10)** (202 nodes, as many unknowns as equations): no exact solutions from 660,000 starts.
- **U(6,6,8,11)** (238 nodes): one family becomes positive (file b, solution 5).
- **U(6,6,8,12)** (283 nodes): four families become positive (file b, solutions 2, 6, 18 and 20).
- **U(6,6,11,11)** (334 nodes): none becomes positive; the best margin is −0.036.

As before, the "position" rejections were E-orbit parameters with t > 1/2, fixed by canonicalizing. λ_max annealing (3 × 800 steps, then 6 × 1,600 steps on the best two) reached a reference λ_max of 2.11e5 for U(6,6,8,12) #6 and 4.52e5 for U(6,6,8,11) #5.

| Element | Space | Pattern | Eq./unknowns | Min weight·n | Krawczyk | Unisolvence (U, face) |
|---|---|---|---|---:|---|---|
| ML6n283 | U(6,6,8,12) | V, E2, 2E, 3F, 2F6, C, 2I4, 2I6, 8I12, 2I24 | 52/59 | 0.017 | pass, w ≥ 5.89e-5 | ≤ 5.5e-4, ≤ 1.4e-10 (39-dim) |
| ML6n238 | U(6,6,8,11) | V, E2, 2E, 3F, 2F6, 3I4, 7I12, I24 | 45/49 | 0.0039 | pass, w ≥ 1.65e-5 | ≤ 4.1e-5, ≤ 3.7e-10 (39-dim) |

| Element | Nodes | Ref. λ_max | λ_max·h² (N=1) | 11-mode error at N=1, 2 | Rate | Cost at N=2 | Cost scaled to 5.1e-5 |
|---|---:|---:|---:|---|---:|---:|---:|
| ML6n311b | 311 | 3.50e5 | 2.48e5 | 8.4e-3, 5.9e-5 | 7.17 | 4.85e9 | 5.2e9 |
| **ML6n298** | 298 | 2.52e5 | **1.70e5** | 1.6e-2, 5.1e-5 | 8.31 | 3.89e9 | **3.9e9** |
| ML6n283 | 283 | **2.11e5** | 1.98e5 | 1.9e-2, 8.1e-5 | 7.86 | 3.49e9 | 4.4e9 |
| ML6n238 | **238** | 4.52e5 | 3.01e5 | 2.1e-2, 8.8e-5 | 7.86 | 3.38e9 | 4.5e9 |

The cost scaling uses cost ∝ error^(−4/rate), with the rate measured between N=1 and N=2. ML6n238 is the smallest proven degree-6 element so far. At equal accuracy both new elements cost about 13–15% more than ML6n298, which therefore stays the cheapest degree-6 element.

**Why (follow-up).** The λ_max·h² values in the table above come from the N=1 Dirichlet mesh, which is too coarse to predict the time step. The periodic Bloch value and the N=2 mesh value agree with each other and show that ML6n283 really does have the smallest λ_max:

| Element | Ref. λ_max | Bloch λ_max·h² | N=2 λ_max/4 | Dispersion error at kh=3 | Unknowns per cell | Unknowns·√λ·e^(1/3) |
|---|---:|---:|---:|---:|---:|---:|
| ML6n298 | 2.52e5 | 2.21e5 | 2.08e5 | 8.5e-7 | 1,188 | **5.3e3** |
| ML6n283 | 2.11e5 | **2.11e5** | 2.07e5 | 1.36e-6 | 1,278 | 6.5e3 |
| ML6n238 | 4.52e5 | 3.97e5 | 3.87e5 | 1.57e-6 | 1,008 | 7.4e3 |

The dispersion error is the relative error of the lowest Bloch eigenvalue on the periodic mesh at |k|h = 3, maximised over 4 directions; it falls between kh = 2 and 3 at rate ≈ 11.6, close to the asymptotic 2p = 12. It needs the high-precision stiffness matrix (`fem_test.reference_matrices_hp`), because the float Vandermonde inverse leaves Sl asymmetric at about 1e-4, which swamps the small eigenvalues. Asymptotically, cost ∝ unknowns per cell × √λ_max × C^(4/2p) = … × C^(1/3). The last column reproduces the measured ranking. ML6n283 loses on its error constant (1.6× ML6n298's) and on unknowns per cell: periodic counts weight interior nodes 6×, and it has 165 interior nodes against 120.

**Re-annealing on the Bloch λ_max** (`src/p6_anneal.py --objective bloch`, 4 × 1,200 steps per family) lowers it only slightly: ML6n298 2.21e5 → 2.15e5, ML6n283 2.11e5 → 2.00e5, ML6n238 3.97e5 → 3.78e5. That is at most 2.7% more time step, which cannot close ML6n283's 13% gap, so these points were not re-certified (`results/p6_bloch_n{298,283,238}.*`). All three families sit near their λ_max optimum. A cheaper degree-6 element needs a smaller error constant or fewer interior nodes, not a smaller λ_max.

**Bug fixed in the Bloch assembly** (`fem_test.bloch_lambda_max`, `p6_spaceopt.py`). On the N=1 periodic mesh one tet contains two copies of the same periodic vertex, (0,0,0) and (1,1,1), and `K[np.ix_(d, d)] +=` dropped one of their contributions. It now uses `np.add.at`. Effect on earlier recorded values is at most 0.9% (ML5n123-s27112 4.20e4 → 4.24e4, ML5n115 8.56e4 → 8.59e4), so the F9 results stand.

Files: `results/elements/ML6n283*.json` and `results/elements/ML6n238*.json`; `results/p6_ML6n{283,238}.jsonl`; `results/p6_maxmin_668*.json` and `results/p6_maxmin_661111*.json`; `results/p6_anneal_margin_{66811,p2_8_11}.*`; `results/p6_anneal_lmax_668*`; `results/cost_ML6n{283,238}.json`.

**ML6n272 in U(6,7,9,11): the cheapest degree-6 element (proven).** The cost model above says to cut unknowns per cell or the error constant. Interior nodes count 6× per cell, so I first tried interior degree p3 = 10 (84 interior nodes instead of 120). Five such spaces have positive gaps: U(6,6,10,10) gap 4, U(6,7,10,10) gap 5, U(6,7,9,10) gap 3, U(6,6,9,10) gap 2 and U(6,7,8,10) gap 1. With p3 = 9 the interior block alone is two equations short (16 unknowns, 18 equations; F3), although the total gap is 0 for U(6,6,9,9) and +1 for U(6,7,9,9). All five almost never solve: 60,000 starts each gave one exact solution in total (U(6,6,9,10), margin −132). The edge-enriched U(6,7,9,11) (p1 = 7, 3 E orbits and no E2, 272 nodes, gap 7) gave 9 exact solutions. Margin annealing (6 × 8 walkers) turned solution 3 positive, and Bloch λ_max annealing (12 × 1,200 steps, floor 5e-4) took it to 5.75e5.

The scorer `src/p6_dispersion.py` uses unknowns per cell × √(Bloch λ_max) × e(kh=3)^(1/3), with the high-precision stiffness matrix (2–6 min per element):

| Element | Unknowns per cell | Bloch λ_max·h² | e(kh=2) | e(kh=3) | Rate | Score |
|---|---:|---:|---:|---:|---:|---:|
| ML6n298 | 1,188 | 2.21e5 | 7.7e-9 | 8.5e-7 | 11.6 | 5.30e3 |
| **ML6n272** | **1,099** | 5.75e5 | **9.6e-10** | **1.11e-7** | 11.7 | **4.01e3** |

Its λ_max is 2.6× higher, but the error constant is 7.7× smaller, and cost depends only on its cube root.

**ML6n272** has pattern V, 3E, F3, 3F, 3F6, 3I4, 7I12, I24; 47 equations and 54 unknowns. It is proven:

- **Krawczyk:** passes; minimum weight ≥ 5.99e-5 (× n = 0.016); all coordinates > 0.
- **Unisolvence:** U (≤ 4.9e-5) and the 49-dimensional face trace (≤ 4.0e-9).
- **Independent checks:** exactness to 6.7e-16; unisolvence ratio 4.5e-12; minimum node distance 0.046.

| Element | Nodes | λ1 error at N=1, 2 | Rate | 11-mode error at N=1, 2 | Rate | Cost at N=2 | Cost at 5.1e-5 | Cost at 1e-5 |
|---|---:|---|---:|---|---:|---:|---:|---:|
| ML6n298 | 298 | 5.14e-5, 7.61e-8 | 9.40 | 1.6e-2, 5.1e-5 | 8.31 | 3.89e9 | 3.9e9 | 8.5e9 |
| **ML6n272** | 272 | **1.99e-5, 9.79e-9** | **10.99** | 1.6e-2, **1.86e-5** | **9.75** | 5.29e9 | **3.5e9** | **6.8e9** |

Costs at other errors are scaled from N=2 with the measured 11-mode rate. ML6n272 is 10% cheaper than ML6n298 at 5.1e-5 and about 20% cheaper at 1e-5, approaching the asymptotic 24% predicted by the score. Its N=2 λ_max/4 = 5.55e5 matches the Bloch value; the N=1 Dirichlet value (4.83e5) is low, as before. Degree 6 is still costlier than degree 5 at 5e-5 (ML5n123 1.5e9), but the gap is narrowing as the target error tightens.

**Lesson:** the error constant varies by almost an order of magnitude between degree-6 spaces, much more than λ_max does along a family. Edge enrichment (p1 = 7) is what bought it here. The next searches should score candidates with `p6_dispersion.py` rather than with λ_max alone.

Files: `results/elements/ML6n272*.json`, `results/p6_ML6n272.jsonl`, `results/p6_maxmin_{661010,671010,67910,66910,67810,67911}.*`, `results/p6_anneal_margin_67911.*`, `results/p6_bloch_67911_3.*`, `results/cost_ML6n272.json`, `src/p6_dispersion.py`.

**Other edge-enriched spaces: no element beats ML6n272.** I searched four more spaces with p1 ≥ 7 (60,000 starts each), then annealed the margins (top 6 per space × 8 walkers), annealed the Bloch λ_max and scored with `p6_dispersion.py`:

| Space | Nodes | Unknowns per cell | Exact solutions | Positive families | Best Bloch λ_max | e(kh=3) | Score |
|---|---:|---:|---:|---|---:|---:|---:|
| U(6,7,8,11) | 244 | 1,015 | 2 | #0 (margin +0.018) | 6.96e5 | 2.41e-7 | 5.27e3 |
| U(6,8,9,11) | 278 | 1,106 | 11 | #6 | 6.0e8 | 8.2e-8 | 1.2e5 |
| U(6,7,10,11) | 304 | 1,195 | 2 | none (best −42.6) | | | |
| U(6,7,8,12) | 289 | 1,285 | 26 | #24, #17, #12, #11 | 4.04e5 (#24) | 1.17e-7 | **3.99e3** (#24) |
| *ML6n272* | 272 | 1,099 | | | 5.75e5 | 1.11e-7 | *4.01e3* |

U(6,7,8,12) #24 ties ML6n272: its score is 0.4% lower, well within the model's accuracy, and it has 17 more nodes, so it was not certified. Its dispersion rate is 12.7 against 11.7, which might help at very tight errors. The smallest space, U(6,7,8,11), has 8% fewer unknowns per cell, but its λ_max plateaus at 6.96e5 (6 × 2,000 steps), about 1.75× the 4.0e5 it would need to win. All positive families with p1 = 7 have error constants of 1.2–2.6e-7, against 8.5e-7 for ML6n298, so edge enrichment reliably lowers the error constant. p1 = 8 gave only one stiff family. ML6n272 stays the cheapest degree-6 element. Files: `results/p6_maxmin_{67811,68911,671011,67812}.*`, `results/p6_anneal_margin_p1_7.*`, `results/p6_bloch_{67811_0,67812_*,68911_6}*`.

## F16. Edge enrichment at degrees 5 and 4: ML5n129 and ML4n72 (proven); degree 5 now beats degree 4 below about 5e-6

F15 found that the error constant varies far more between spaces than λ_max does along a family, and that edge enrichment (p1 = p + 1) lowers it. The degree-5 work (F9–F12) had only tuned λ_max, so I applied the same recipe one and two degrees down.

**Spaces.** `src/pm_scan.py` computes dimension, node counts, equations and the best unknowns − equations gap over the character-filtered patterns for every U(p, p1, p2, p3). Degree 5 with p1 ∈ {6, 7} (33 spaces, `results/p5_pm_scan.jsonl`): the smallest gaps ≥ 0 are U(5,6,6,8) (109 nodes, gap 0), U(5,6,7,7) (114, 0), U(5,7,7,7) (120, 0), U(5,6,7,8) (129, 2), U(5,6,6,9) (130, 1) and U(5,7,7,8) (135, 2). Degree 4 with p1 ∈ {4, 5, 6} (37 spaces, `results/p4_pm_scan.jsonl`): U(4,5,5,5) (56, 0), U(4,5,5,6) (62, 0), U(4,5,5,7) (72, 2), U(4,5,6,6) (78, 1).

**Search.** `src/maxmin.py`, top pattern by gap, 20,000 starts per space; then margin annealing of the top 6 per space (8 walkers × 2,000 steps), Bloch λ_max annealing (8 × 1,000 steps, floor 5e-4) and `p6_dispersion.py` scoring. Every gap-0 space gave **no exact solutions**, as at degree 6.

| Space | Nodes | Exact | Positive | Best Bloch λ_max·h² | e(kh=3) | Score |
|---|---:|---:|---|---:|---:|---:|
| U(5,6,7,8) | 129 | 109 | 12 directly | 4.77e4 (#107) | 4.1e-6 | **651** |
| U(5,6,7,9) | 150 | 33 | #21 after annealing | 1.13e5 | 5.4e-6 | 1,446 |
| U(5,6,6,9) | 130 | 10 | none (best −0.27) | | | |
| U(5,6,8,8) | 153 | 98 | none (best −0.06) | | | |
| U(5,7,7,8) | 135 | 105 | none (best −0.014) | | | |
| *ML5n123-s27112* | 123 | | | 4.24e4 | 4.5e-5 | *1,573* |
| *ML5n115* | 115 | | | 8.59e4 | 4.6e-5 | *2,132* |
| U(4,5,5,7) | 72 | 694 | 68 directly | 1.09e4 (#426) | 2.3e-4 | **349** |
| *ML4n60 (2.2.2.1 space)* | 60 | | | 8.43e3 | 8.5e-4 | *477* |

All 12 positive U(5,6,7,8) solutions have e(kh=3) between 1.8e-6 and 5.3e-6, 8–25× below ML5n123's; the family of #107/#69 also has nearly ML5n123's λ_max. At degree 4 the gain is smaller: a 3.7× smaller error constant, partly paid for by 1.3× λ_max and 24% more unknowns per cell.

**ML5n129** (U(5,6,7,8), pattern V, E2, 2E, 3F, F6, C, I4, I6, 2I12; 24 equations, 26 unknowns, so a two-parameter family) is proven:

- **Krawczyk:** passes; minimum weight ≥ 8.95e-5 (× n = 0.0115); all coordinates > 0.
- **Unisolvence:** U (≤ 5.7e-9) and the 33-dimensional face trace (≤ 2.2e-11).
- **Independent checks:** exactness to 6.4e-16; unisolvence ratio 1.8e-8; minimum node distance 0.095.

**ML4n72** (U(4,5,5,7), pattern V, 2E, 2F, 2I4, I12; 14 equations, 16 unknowns) is proven: Krawczyk passes with minimum weight ≥ 5.03e-4 (× n = 0.036); U (≤ 7.9e-11) and the 21-dimensional face trace (≤ 3.4e-13) are unisolvent; exactness to 9.4e-16; minimum node distance 0.116.

**Cost at equal accuracy** (`cost_compare.py`, 11 Dirichlet modes, same model as F12):

| Element | N | DOFs | Max error | Cost |
|---|---:|---:|---:|---:|
| ML5n129 | 2 | 3,997 | 8.0e-4 | 3.4e8 |
| ML5n129 | 3 | 12,799 | 8.1e-6 | 1.7e9 |
| ML5n129 | 4 | 29,545 | 3.8e-7 | 5.6e9 |
| ML5n129 | 5 | 56,791 | 3.5e-8 | 1.4e10 |
| ML4n72 | 3 | 6,688 | 2.7e-4 | 2.6e8 |
| ML4n72 | 4 | 15,405 | 3.0e-5 | 8.3e8 |
| ML4n72 | 5 | 29,576 | 5.4e-6 | 2.0e9 |
| ML4n72 | 6 | 50,527 | 1.3e-6 | 4.2e9 |

At the same mesh ML5n129's error is 8–18× below ML5n123's. Interpolating log cost against log error (* = extrapolated beyond the measured range):

| Error | ML4n60 | ML4n72 | ML5n123 | ML5n129 |
|---|---:|---:|---:|---:|
| 1e-4 | 5.4e8 | **4.4e8** | 1.3e9 | 7.1e8 |
| 1e-5 | 1.9e9 | **1.5e9** | 3.5e9 | 1.6e9 |
| 5e-6 | 2.7e9* | 2.1e9 | 4.8e9 | 2.1e9 |
| 1e-6 | 6.3e9* | 4.8e9* | 9.6e9 | **3.9e9** |
| 1e-7 | 2.1e10* | 1.6e10* | 2.6e10* | **9.2e9** |

**Consequence (revises F12).** ML5n129 is 2.2–2.5× cheaper than ML5n123 at every error. It beats the published ML4n60 below about 1e-5 and the new ML4n72 below about 5e-6; at 1e-7 it is about 1.7× cheaper than ML4n72. F12's break-even with degree 4 moves from about 1e-8 to about 5e-6. Degree 6 (ML6n272, 3.5e9 at 5.1e-5) is now about 3.8× costlier than ML5n129 at that error. ML4n72 is 20–25% cheaper than ML4n60, so the error-constant lesson holds at degree 4 too, though weaker. The dispersion score predicted both rankings correctly before any mesh run.

Bug fixed: `maxmin.correct` now treats a failed `lstsq` (SVD non-convergence) or a non-finite step as a rejected correction; it crashed phase 2 of the first U(5,6,7,9) run.

Files: `results/elements/ML5n129*.json`, `results/elements/ML4n72*.json`, `results/p5_ML5n129.jsonl`, `results/p4_ML4n72.jsonl`, `results/p{4,5}_pm_scan.*`, `results/p5_maxmin_{5668,5669,5677,5678,5679,5688,5777,5778}.*`, `results/p4_maxmin_{4555,4556,4557,4566}.*`, `results/p5_anneal_margin_enriched.*`, `results/p5_bloch_*`, `results/p4_bloch_4557_426.*`, `results/cost_ML5n129.json`, `results/cost_ML4n72.json`, `results/dispersion_baselines.jsonl`, `src/pm_scan.py`, `src/z_to_element.py`.

## F17. Stiffness quadrature rules for the new elements (verified exactness and C7; numerical accuracy and time step)

Geevers, Mulder and van der Vegt 2019 (`research/geevers2019.pdf`, read 2026-12-05) require a stiffness rule to have positive weights (C6), to be spurious-free (C7: ∇u = 0 at every point only for constant u ∈ U), and to be exact on P_{p−1} ⊗ DU (C8). Their rules use interior orbits only, are found by Newton from random starts, and are checked against dispersion error and time step.

**Equations** (`src/stiffness_rule.py`, exact rational rank of the symmetrized products). The counts reproduce Geevers' parameter numbers: ML3n32 needs 8 and ML4n60 needs 16. (These are equations for the stiffness rule; the element ML3n32 itself has 7, F1.) For ML4n61/65 the count is 18, while they used a 19-function superset.

| Element | D | C8 equations | Full P_D | Symmetric record (Chuluunbaatar 2022) | Any PI record (Cubature Atlas) |
|---|---:|---:|---:|---:|---:|
| ML4n72 | 9 | 17 | 18 | 59 | 55 |
| ML5n115, ML5n129 | 11 | 27 | 27 | 98 | 91 |
| ML6n238, ML6n272 | 15 | 53 | 54 | 209 | 203 |
| ML6n298 | 15 | 54 | 54 | 209 | 203 |
| ML6n283, ML6n311b | 16 | 62 | 64 | 248 | 245 |

ML6n238 and ML6n272 have the same 53-dimensional C8 subspace, and so do ML6n283 and ML6n311b, so one rule serves each pair. Unlike at degree 3–4, the saving over a full degree-D rule is 0–2 equations, so new rules can only be a few points smaller than the records.

**Search.** `src/stiffness_search.py` runs the mlsearch LM solver on the C8 system over all interior orbit configurations, in order of point count. It reproduces Geevers' 21-point ML3n32 and 51-point ML4n60 rules to all printed digits; the 51-point rule needs about 8,000 starts per hit. `src/stiffness_elim.py` removes orbits from a published rule while the parameter slack allows, either by direct re-solve or by continuation along the solution family until a weight reaches zero.

- **ML4n72:** 20,000 starts in each of the 93 configurations with 40–55 points. There is no rule below 54 points. There is exactly one 54-point rule, (0,3,1,3,0), found both by search and by eliminating two orbits from Chuluunbaatar's 59. At 55 points there is a one-parameter family, (1,3,1,3,0).
- **Degree 15:** removing the centroid from Chuluunbaatar's 209 gives **208 points** (53 parameters, slack 0).
- **Degree 16:** continuation removes one I4 orbit from Chuluunbaatar's 248, giving **244 points**. Below the 244-point step, every walk hits the boundary of the tetrahedron or stalls.

All rules are fully symmetric with all points interior.

**Verification** (`src/stiffness_verify.py`). Exactness is checked on every unsymmetrized product ∂ₐb_k·λ^g, and the reference stiffness must have nullity 1 (C7). Lagrange gradients at the points are computed in 40-digit arithmetic. The Bloch λ_max·h² and dispersion error e(kh=3) are compared with exact integration. The score is the F15 cost score n_cell·√λ_max·e^(2/p).

| Element | Rule | Points | Min w·n | Time step | Error | Score vs exact |
|---|---|---:|---:|---:|---:|---:|
| ML4n72 | **ML4n72-stiffness-q55** (new) | 55 | 0.44 | ×1.09 | ×0.90 | **×0.87** |
| ML4n72 | ML4n72-stiffness-q54 (new) | 54 | 0.08 | ×1.08 | ×1.56 | ×1.16 |
| ML4n72 | Chuluunbaatar 59 | 59 | 0.13 | ×1.07 | ×1.00 | ×0.93 |
| ML5n129 | **Atlas 91** (not symmetric) | 91 | 0.15 | ×1.10 | ×0.75 | **×0.81** |
| ML5n129 | Chuluunbaatar 98 | 98 | 0.07 | ×0.91 | ×0.73 | ×0.96 |
| ML6n272 | **ML6n272-stiffness-q208** (new) | 208 | 0.09 | ×1.11 | ×0.84 | **×0.85** |
| ML6n238 | ML6n272-stiffness-q208 (new) | 208 | 0.09 | ×1.19 | ×0.97 | ×0.83 |
| ML6n298 | **Chuluunbaatar 209** | 209 | 0.09 | ×1.28 | ×0.25 | **×0.49** |
| ML6n283 | ML6n283-stiffness-q244 (new) | 244 | 0.13 | ×1.06 | ×0.83 | ×0.89 |
| ML6n283 | Chuluunbaatar 248 | 248 | 0.08 | ×1.16 | ×0.95 | ×0.85 |
| ML6n311b | **ML6n283-stiffness-q244** (new) | 244 | 0.13 | ×1.07 | ×0.71 | **×0.84** |

Every rule passes C6–C8: exactness error ≤ 2.5e-15 relative, and the reference stiffness has nullity 1. On the unit-cube Dirichlet problem, the λ₁ error of ML4n72 with q55 falls from 2.77e-5 to 1.13e-6 between N = 2 and N = 3, a rate of 7.9 against 2p = 8 (exact integration: 7.8). ML5n129 with the 91-point rule goes from 3.2e-7 to 3.1e-9, a rate of 11.4 (exact integration: 10.7).

As in Geevers 2019, a good stiffness rule keeps or improves accuracy and time step. Here, unlike there, the effect is often 10–20%. The fewest points is not always best: the 54-point ML4n72 rule has a 1.56× larger error constant than the 55-point family, which costs far more refinement than the one point saves. So rules must be ranked by the dispersion score, not by point count.

**ML6n298 changes most.** With Chuluunbaatar's 209-point rule, its error constant falls 4× and its time step grows 1.28×. Mesh check at N = 3: the worst error over modes up to (2,2,2) is 4.9e-7 against 1.86e-6 with exact integration, and λ_max is 1.15e6 against 1.94e6. At N = 2 the two errors are equal: 5.3e-5 against 5.1e-5.

| N = 3 (162 cells) | Max error | λ_max | Cost (cells·n²·√λ_max) | Cost at ML6n272's error (rate 12, cost ∝ h⁻⁴) |
|---|---:|---:|---:|---:|
| ML6n272, exact | 2.77e-7 | 5.13e6 | 2.7e10 | 2.7e10 |
| ML6n272, q208 | 2.54e-7 | 4.21e6 | 2.5e10 | 2.5e10 |
| ML6n298, exact | 1.86e-6 | 1.94e6 | 2.0e10 | 3.8e10 |
| ML6n298, Chuluunbaatar 209 | 4.88e-7 | 1.15e6 | 1.5e10 | **1.9e10** |

**Consequence (revises F15 when the stiffness is computed by quadrature).** With exact integration ML6n272 is the cheapest degree-6 element, as F15 found. With the best stiffness rule for each, ML6n298 + Chuluunbaatar 209 is about 20% cheaper than ML6n272 + q208. This rests on one mesh (N = 3) and an assumed rate of 12, and the cost model leaves out the cost of the quadrature matvec, which depends on the point count (208 against 209).

Files: `src/stiffness_{rule,search,elim,tables,verify,export,summary}.py`, `results/stiffness/ML4n72-stiffness-q55.json`, `results/stiffness/ML4n72-stiffness-q54.json`, `results/stiffness/ML6n272-stiffness-q208.json`, `results/stiffness/ML6n283-stiffness-q244.json`, `results/stiffness/verify_*.json`, `results/stiffness/summary.json`, `results/stiffness/{stiff,elim,elimc}_*.{json,log}`, `results/stiffness/atlas/` (Cubature Atlas rules, CC BY 4.0). In `verify_ML4n72.json`, `ML4n72-q55-1` is the saved q55 rule; q55-2…7 are other samples of its family.

## F18. Larger degree-4 spaces: ML4n88 and ML4n94 (proven); degree 4 is again cheaper than degree 5 at every measured error

F16 searched only the four smallest degree-4 spaces with p1 = 5. This finding searches the other 19 spaces with p1 ∈ {5, 6} from the scan (`results/p4_pm_scan.jsonl`, 84–174 nodes). Each space has exactly one pattern that passes the character filter. The pipeline is the F16 one: `maxmin.py` with 20,000 starts, then dispersion scoring. One addition: **every** valid solution is scored (`src/screen_score.py`), not only the first. The score is n_cell·√(Bloch λ_max)·e(kh)^(2/p), the F15 score. "kh=3" uses the error at |k|h = 3, as before. "kh=1" uses the error at |k|h = 1, which lies in the asymptotic (kh)^8 regime.

| Space | Nodes | Unknowns per cell | Gap | Exact | Valid | Best Bloch λ_max·h² | e(kh=3) | Best score (kh=3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U(4,6,6,6) | 84 | 216 | 1 | 0 | 0 | | | |
| **U(4,5,6,7)** | 88 | 269 | 3 | 1,174 | 72 | 5.98e3 | 8.4e-5 | 191 (#616) |
| **U(4,6,6,7)** | 94 | 276 | 3 | 1,556 | 54 | 1.42e4 | 1.2e-5 | **115** (#135) |
| U(4,5,5,8) | 87 | 311 | 3 | 2,373 | 94 | 1.82e4 | 1.5e-4 | 522 |
| U(4,5,7,7) | 108 | 329 | 4 | 585 | 0 | | | |
| U(4,6,7,7) | 114 | 336 | 4 | 663 | 0 | | | |
| U(4,5,6,8) | 103 | 359 | 4 | 3,559 | 170 | 2.56e4 | 2.0e-5 | 257 |
| U(4,6,6,8) | 109 | 366 | 4 | 4,637 | 62 | 7.37e4 | 6.5e-6 | 253 |
| U(4,5,7,8) | 123 | 419 | 5 | 2,137 | 93 | 1.76e4 | 1.6e-5 | 221 |
| U(4,6,7,8) | 129 | 426 | 5 | 2,238 | 39 | 3.75e4 | 5.5e-6 | 193 |
| U(4,5,5,9) | 108 | 437 | 6 | 1,834 | 116 | 5.96e4 | 2.0e-4 | 1,517 |
| U(4,5,6,9) | 124 | 485 | 7 | 2,597 | 163 | 1.65e5 | 2.6e-5 | 998 |
| U(4,5,8,8) | 147 | 491 | 7 | 2,715 | 64 | 5.1e5 | 8.1e-6 | 999 |
| U(4,6,6,9) | 130 | 492 | 7 | 2,984 | 48 | 4.72e4 | 2.9e-5 | 575 |
| U(4,6,8,8) | 153 | 498 | 7 | 2,653 | 38 | 4.22e5 | 4.0e-5 | 2,036 |
| U(4,5,7,9) | 144 | 545 | 8 | 1,603 | 54 | 3.79e5 | 8.8e-6 | 995 |
| U(4,6,7,9) | 150 | 552 | 8 | 1,441 | 39 | 9.75e5 | 1.8e-6 | 734 |
| U(4,5,8,9) | 168 | 617 | 10 | 1,796 | 35 | 1.89e5 | 7.1e-5 | 2,254 |
| U(4,6,8,9) | 174 | 624 | 10 | 1,749 | 44 | 4.22e5 | 1.1e-4 | 4,260 |
| *ML4n72* (U(4,5,5,7)) | 72 | 221 | 2 | | | 1.09e4 | 2.3e-4 | *349* |

The gap-1 space U(4,6,6,6) gave no exact solutions; its interior block has 4 unknowns for 5 equations (F3). A gap of 1 does not rule them out in general: U(5,5,7,8) (F4) and U(5,6,6,9) (F16) have exact solutions. U(4,6,6,6) is the only one of these spaces with fewer unknowns per cell than ML4n72. The best e(kh=3) per space ranges from about ML4n72's (U(4,5,5,8), U(4,5,5,9)) to 130× below it (U(4,6,7,9)). Spaces with p1 = 6 mostly have the smallest: e(kh=2) for U(4,6,6,7) is 9× below ML4n72's, and e(kh=1) is 8× below. The largest spaces lose on unknowns per cell and on λ_max.

**The kh=1 score is not a reliable predictor.** It ranks U(4,6,7,8) #246 first (0.53 against 4.8 for ML4n72), with e(kh=1) ≈ 4e-11. On the mesh, though, #246 costs the same as ML5n129 (table below). The cube test with 11 modes at N = 2–6 runs at |k|h ≈ 2–5, where higher-order terms matter. The kh=3 score picked out the two leaders, but beyond that it is only a rough guide: it puts #246 well ahead of ML4n72, while on the mesh the two cost the same down to 5e-6.

**Annealing on λ_max alone can hurt.** `p6_anneal.py --objective bloch` (8 walkers × 1,000 steps, floor 5e-4):

| Point | λ_max | e(kh=3) | Score at kh=3 |
|---|---:|---:|---:|
| U(4,5,6,7) #616 before | 5.98e3 | 8.4e-5 | 191 |
| U(4,5,6,7) #616 after | 5.41e3 | 1.4e-4 | 235 |
| U(4,6,6,7) #135 before | 1.42e4 | 1.2e-5 | 115 |
| U(4,6,6,7) #135 after | 8.28e3 | 2.0e-5 | 112 |

So #616 was kept as found, and #135 was kept annealed. Along these families the error constant moves as much as λ_max does, so a future anneal should target the score itself.

The annealed #616 first failed `valid` with "position": its second E-orbit parameter had drifted to 0.626 = 1 − 0.374, which gives the same node set. Canonicalizing it fixes this (`p4_bloch_4567_616.json`).

**Cost at equal accuracy** (`cost_compare.py`, 11 Dirichlet modes, exact stiffness, cost = cells·nodes²·√λ_max; candidates in `results/p4_cost_candidates.json`):

| Element | N | DOFs | Max error | Cost |
|---|---:|---:|---:|---:|
| ML4n88 | 3 | 8,200 | 1.14e-4 | 2.9e8 |
| ML4n88 | 4 | 18,861 | 9.3e-6 | 9.2e8 |
| ML4n88 | 5 | 36,176 | 1.25e-6 | 2.2e9 |
| ML4n88 | 6 | 61,759 | 2.42e-7 | 4.6e9 |
| ML4n94 | 2 | 2,677 | 1.13e-3 | 7.5e7 |
| ML4n94 | 3 | 8,479 | 9.7e-6 | 3.9e8 |
| ML4n94 | 4 | 19,465 | 2.96e-6 | 1.2e9 |
| ML4n94 | 5 | 37,291 | 7.07e-7 | 3.0e9 |
| ML4n94 | 6 | 63,613 | 1.91e-7 | 6.2e9 |

Interpolating log cost against log error (* = extrapolated):

| Error | ML4n72 | ML5n129 | U(4,6,7,8) #246 | U(4,6,6,8) #1685 | **ML4n94** | **ML4n88** |
|---|---:|---:|---:|---:|---:|---:|
| 1e-4 | 4.4e8 | 7.1e8 | 6.9e8 | 7.0e8 | **1.7e8** | 3.1e8 |
| 1e-5 | 1.5e9 | 1.6e9 | 1.6e9 | 1.7e9 | **3.8e8** | 8.9e8 |
| 5e-6 | 2.1e9 | 2.1e9 | 2.0e9 | 2.2e9 | **7.4e8** | 1.2e9 |
| 1e-6 | 4.8e9* | 3.9e9 | 3.8e9 | 4.1e9 | **2.4e9** | **2.5e9** |
| 5e-7 | 6.9e9* | 5.0e9 | 5.0e9 | 5.4e9 | 3.6e9 | **3.4e9** |
| 2e-7 | 1.1e10* | 7.1e9 | 7.1e9 | 7.6e9 | 6.1e9 | **5.1e9*** |
| 1e-7 | 1.6e10* | 9.2e9 | 9.2e9 | 9.9e9 | 8.9e9* | **6.9e9*** |

ML4n94 converges irregularly: the error drops 116× from N = 2 to N = 3 but only 3.3× from N = 3 to N = 4. The maximum over 11 modes includes modes whose error changes sign. This is what makes it so cheap at 1e-5. Its rate settles near 7 at N = 5–6.

**ML4n88** (U(4,5,6,7) = P4 + edge degree 5 + face degree 6 + interior degree 7; pattern V, 2E, F3, F, F6, 2I4, I12; 15 equations, 18 unknowns, so a three-parameter family) is proven:

- **Krawczyk:** passes; minimum weight ≥ 1.865e-4 (× n = 0.016); all coordinates > 0.
- **Unisolvence:** U (≤ 3.4e-10) and the 25-dimensional face trace (≤ 2.3e-12).
- **Independent checks:** exactness to 7.5e-16; unisolvence ratio 3.9e-7; minimum node distance 0.113.

Bloch λ_max·h² is 5.98e3, the smallest of any degree-4 element so far (ML4n60's best space: 8.43e3).

**ML4n94** (U(4,6,6,7); pattern V, E2, 2E, F3, F, F6, 2I4, I12; 16 equations, 19 unknowns) is proven:

- **Krawczyk:** passes; minimum weight ≥ 1.885e-4 (× n = 0.018); all coordinates > 0.
- **Unisolvence:** U (≤ 2.0e-10) and the 28-dimensional face trace (≤ 1.0e-11).
- **Independent checks:** exactness to 7.0e-16; unisolvence ratio 4.3e-7; minimum node distance 0.099.

**Consequence (revises F16).**

- ML4n94 is the cheapest element from 1e-4 down to about 1e-6. Between 1e-4 and 5e-6 it is 2.6–4× cheaper than ML4n72 and 2.8–4× cheaper than ML5n129.
- ML4n88 is cheapest from about 1e-6 down to 2.4e-7, the finest error measured. There it is 1.4× cheaper than ML5n129 and about 2× cheaper than ML4n72.
- So degree 4 is again cheaper than degree 5 at every measured error. F16's break-even at 5e-6 no longer holds. The extrapolation shows no crossover even at 1e-7.
- U(4,6,7,8) #246 has the same cell counts as ML5n129 and follows the same cost curve.

Two caveats:
- These costs use exact stiffness. F17 showed a good stiffness rule shifts costs by 10–20%, and these elements have none yet.
- With N = 2–6, all elements are compared at the same few points, so the interpolated costs carry about 20% uncertainty.

Lesson: edge enrichment plus one extra face and interior degree beats the minimal space at degree 4 too. The best spaces are the smallest gap-3 spaces, not the largest.

`maxmin.py` phase 2 (positivity push and validity check) now runs on the worker pool. Before, it ran serially at about 2 s per solution, and these spaces have up to 4,637 solutions.

Files: `results/elements/ML4n{88,94}*.json`, `results/p4_ML4n{88,94}.jsonl`, `results/p4_maxmin_4{5,6}*.{json,log}`, `results/p4_maxmin_run2.sh`, `results/p4_screen_*.jsonl`, `results/p4_bloch_{4567_616,4667_135}.*`, `results/cost_ML4n{88,94}.json`, `results/p4_cost_candidates.json`, `src/screen_score.py`.

## F19. Score annealing, stiffness rules and N = 7–8 for the F18 elements: ML4n88b and ML4n88c (proven); degree 4 stays cheapest down to 6.5e-9

This follows up the F18 open item: anneal ML4n88/ML4n94 on the dispersion score instead of λ_max, find stiffness rules for them, and extend the mesh test to N = 7–8.

**Score objective.** `p6_anneal.py --objective score` minimizes n_cell·√(Bloch λ_max)·e^(2/p). It builds the stiffness from the float Vandermonde, which matches the 40-digit one to 4e-10 at degree 4, so one evaluation takes about 0.1 s. A single kh can be gamed by a sign change of the dispersion error. So `--kref k1,k2` uses e = max_k e(k)·(k_last/k)^(2p), the worst asymptotic constant over the listed kh. This guard matters for ML4n94: its e(kh=2), scaled to kh = 3, is 2× its e(kh=3), so its kh = 3 score of 112 is really about 158. That is why its mesh convergence is irregular (F18).

`--rule FILE` puts a stiffness quadrature rule in the loop. For a fixed rule the quadrature stiffness tensor Σ_q w_q ∂_a b_k(x_q) ∂_b b_l(x_q) does not depend on the nodes, just like the exact one, so the cost is the same.

**Stiffness rules.** For U(4,5,6,7) and U(4,6,6,7), D = 9 (not 10: both have P = 7). The C8 space is all of P_9: 18 equations, the same as a full degree-9 rule (`stiffness_rule.py count`). So any symmetric degree-9 rule qualifies, and one rule serves both elements. The 17-equation ML4n72 rules q54 and q55 are not exact on P_9 (errors 1.7e-6 and 2.6e-7), so they do not qualify.

`stiffness_search.py` over all interior configurations with 40–59 points, 20,000 starts each (`results/stiffness/stiff_P9.*`):
- No positive rule exists below 59 points. Exact real solutions exist at 53, 55, 56, 57 and 58 points (for example (1,3,1,3,0) at 55), but every one has a negative weight.
- At 59 points, configuration (1,4,1,3,0) has 6 distinct positive, spurious-free solutions, a two-parameter family that contains Chuluunbaatar's rule.

So Chuluunbaatar's 59 points is the symmetric minimum within this search. On every element below, the other 5 family members change the score by 3% or less, so CH59 is used throughout. The Cubature Atlas 55-point rule is exact but not symmetric; it raises λ_max and scores 1.3–1.8× worse.

The rule helps U(4,5,6,7) and hurts U(4,6,6,7):

| Element | Stiffness | Bloch λ_max·h² | e(kh=1.5) | e(kh=3) |
|---|---|---:|---:|---:|
| ML4n88 | exact | 5,983 | 1.65e-7 | 8.4e-5 |
| ML4n88 | CH59 | 3,549 | 8.7e-8 | 7.2e-5 |
| ML4n94 | exact | 8,283 | 1.75e-7 | 2.0e-5 |
| ML4n94 | CH59 | 6,271 | 3.1e-7 | 7.9e-5 |

On the mesh, CH59 makes ML4n94 1.2–2.6× costlier (`cost_ML4n94_CH59.json`), so ML4n94 keeps exact stiffness. For ML4n88, CH59 alone (same nodes) cuts the cost by 1.4–1.7× (table below).

**Annealing** (floor 5e-4; `results/p4_anneal_score*.sh`):

| Run | Start | Stiffness in loop | kh | Score before → after |
|---|---|---|---|---:|
| `p4_score_4567_{616,779,798}` | U(4,5,6,7) #616 (ML4n88), #779, #798 | exact | 2, 3 | 191 → 129.6, 128.9, 128.6 |
| `p4_score_4667_{135,1500,718}` | U(4,6,6,7) #135 (ML4n94), #1500, #718 | exact | 2, 3 | 158 → 154.7, 154.6, 154.6 |
| `p4_scoreq_4567_{616,798s}` | ML4n88; exact-annealed #798 | CH59 | 2, 3 | 96.2; **94.7** (ML4n88b) |
| `p4_scoreq_4667_{135,1500s}` | ML4n94; exact-annealed #1500 | CH59 | 2, 3 | 198; 199 |
| `p4_scoreq15_4567_616` | ML4n88 | CH59 | 1.25, 1.5 | 4.73 → **3.25** (ML4n88c) |

- U(4,6,6,7) was already near its optimum. The exact-score anneal of #1500 is only about 2% cheaper than ML4n94 on the mesh at N = 2–6 (`cost_p4_score_exact.json`), so ML4n94 is unchanged.
- In U(4,5,6,7), all three starts reach the same score, about 129. Annealing on the score trades λ_max for error: λ_max goes from 5,983 to 8,195 while e(kh=3) falls from 8.4e-5 to 2.8e-5.

The anneal's choice of kh decides where the element wins. ML4n88b (kh = 2, 3) has a 2.4× lower e(kh=3) than ML4n88 + CH59, but a 3.7× higher e(kh=1). On the mesh its error advantage shrinks from 2.9× at N = 4 to 1.13× at N = 6, and its rate from N = 7 to 8 is 6.8. The 11 cube modes sit at |k|h ≈ 2.7 for N = 4 and ≈ 1.4 for N = 8. ML4n88c (kh = 1.25, 1.5) lowers e(kh=1.5) 2.3× (8.7e-8 → 3.7e-8) and e(kh=1) 1.2× against ML4n88 + CH59, at 5% more λ_max. kh = 1 itself was not used as the objective, because at e ≈ 2e-9 the float stiffness noise is no longer negligible.

**ML4n88b** (U(4,5,6,7), pattern as ML4n88; #798 annealed with exact stiffness, then with CH59 in the loop) is proven:
- **Krawczyk:** passes; minimum weight ≥ 2.487e-4 (× n = 0.022); all coordinates > 0.
- **Unisolvence:** U (≤ 4.0e-10) and the 25-dimensional face trace (≤ 4.2e-12).
- **Independent checks:** exactness 1.1e-15; minimum node distance 0.108.
- **With CH59:** C6–C8 pass (exactness 1.4e-16, nullity 1). Bloch λ_max is 4,140 and e(kh=3) is 3.0e-5.

**ML4n88c** (ML4n88 annealed on kh = 1.25, 1.5 with CH59 in the loop) is proven:
- **Krawczyk:** passes; minimum weight ≥ 2.309e-4 (× n = 0.020); all coordinates > 0.
- **Unisolvence:** U (≤ 2.6e-10) and the face trace (≤ 2.8e-12).
- **Independent checks:** exactness 6.8e-16; minimum node distance 0.111.
- **With CH59:** C6–C8 pass. Bloch λ_max is 3,734 and e(kh=1.5) is 3.7e-8.

Both elements are meant to be used with CH59. With exact stiffness they are worse than ML4n88 (λ_max 7,621 and 6,451).

**Mesh test to N = 8.** At N = 7 the SuperLU factorization behind shift-invert needed more than 15 GB for ML5n129, so `cost_compare.py --solver lanczos` now finds the lowest eigenvalues by plain Lanczos (`which='SA'`, ncv ≥ 80, tol 1e-14), with matvecs only. At N = 4 it agrees with shift-invert to 7 digits in the error. `cost_compare.py --rule` assembles with a quadrature stiffness (40-digit Lagrange gradients, as in `stiffness_verify.py`). New rows (cost = cells·nodes²·√λ_max):

| Element | Stiffness | N = 6 | N = 7 | N = 8 |
|---|---|---|---|---|
| ML4n88 | exact | 2.42e-7, 4.6e9 | 6.08e-8, 8.6e9 | 1.87e-8, 1.47e10 |
| ML4n94 | exact | 1.91e-7, 6.2e9 | 5.97e-8, 1.16e10 | 2.13e-8, 1.97e10 |
| ML4n88 | CH59 | 1.52e-7, 3.6e9 | 3.37e-8, 6.6e9 | 9.2e-9, 1.13e10 |
| ML4n88b | CH59 | 1.34e-7, 3.9e9 | 4.97e-8, 7.2e9 | 2.01e-8, 1.22e10 |
| **ML4n88c** | CH59 | 9.29e-8, 3.7e9 | 1.82e-8, 6.8e9 | **6.5e-9**, 1.16e10 |
| ML5n129 | exact | | 9.4e-10, 5.2e10 | 2.3e-10, 8.9e10 |
| ML5n129 | Atlas 91 | 2.8e-9, 2.6e10 | | |

(error, cost). ML5n129 + Atlas 91 also has N = 2–5: 7.5e-4, 6.9e-6, 3.0e-7, 2.4e-8.

**Cost at equal accuracy** (`src/cost_table.py`, log-log interpolation; * = extrapolated; `results/cost_table_F19.json`):

| Error | ML4n88 | ML4n94 | ML4n88 + CH59 | ML4n88b + CH59 | ML4n88c + CH59 | ML5n129 | ML5n129 + A91 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | 3.1e8 | **1.7e8** | 2.2e8 | 1.9e8 | 2.4e8* | 7.1e8 | 6.1e8 |
| 1e-5 | 8.9e8 | **3.8e8** | 6.2e8 | 4.6e8 | 6.0e8* | 1.6e9 | 1.4e9 |
| 1e-6 | 2.5e9 | 2.4e9 | 1.6e9 | **1.3e9** | 1.5e9 | 3.9e9 | 3.2e9 |
| 2e-7 | 5.1e9 | 6.1e9 | 3.2e9 | 3.1e9 | **2.8e9** | 7.1e9 | 5.8e9 |
| 1e-7 | 6.9e9 | 8.8e9 | 4.2e9 | 4.6e9 | **3.6e9** | 9.2e9 | 7.4e9 |
| 2e-8 | 1.4e10 | 2.0e10* | 8.2e9 | 1.2e10* | **6.6e9** | 1.7e10 | 1.3e10 |
| 1e-8 | 2.0e10* | 2.9e10* | 1.1e10 | 1.9e10* | **9.3e9** | 2.2e10 | 1.7e10 |
| 5e-9 | 2.7e10* | 4.2e10* | 1.5e10* | 2.8e10* | **1.3e10*** | 2.8e10 | 2.1e10 |
| 1e-9 | 5.6e10* | 9.7e10* | **2.8e10*** | 7.2e10* | 3.1e10* | 5.1e10 | 3.6e10* |

**Consequence (extends F18).**
- ML4n94 with exact stiffness stays the cheapest element from 1e-4 to about 1e-5.
- ML4n88b + CH59 is cheapest near 1e-6.
- ML4n88c + CH59 is cheapest from about 5e-7 down to 6.5e-9, the finest error measured. There it is 1.9–2.1× cheaper than F18's ML4n88 and 1.8–2.1× cheaper than ML5n129 with its best rule.
- Degree 4 therefore stays cheaper than degree 5 over the whole measured range. The degree-5 element converges faster: ML5n129 + A91 has rate 11.9 from N = 5 to 6, against 7.7 for ML4n88c from N = 7 to 8. Extrapolating, the two cross near 1e-9.
- ML4n94's advantage was pre-asymptotic. At N = 7–8 it is the costliest of the F18 elements, because its λ_max is the largest.

Lessons:
1. Score the element together with its stiffness rule. The same rule raised one element's error constant 4× and lowered another's, and re-annealing with the rule in the loop gains another 1.25× in score.
2. The kh of the objective must match the target error range. kh = 2–3 tunes for 1e-5–1e-6, kh ≈ 1.5 tunes for 1e-7–1e-8.

Caveats:
- The cost model counts element matvecs at nodes², not the cost of a 59-point quadrature matvec (as in F17).
- The extrapolated degree-4/5 crossover rests on two degree-4 meshes in the asymptotic range.

Files:
- Code: `src/p6_anneal.py` (score objective, `--kref`, `--rule`, `--workers`), `src/cost_compare.py` (`--solver lanczos`, `--rule`), `src/cost_table.py`, `src/stiffness_rule.py` (ML4n88, ML4n94).
- Elements: `results/elements/ML4n88{b,c}*.json`, `results/p4_ML4n88{b,c}.jsonl`.
- Anneals: `results/p4_score{,q,q15}_*.{json,log}`, `results/p4_anneal_score*.sh`.
- Rules: `results/stiffness/stiff_P9.{json,log}`, `results/stiffness/verify_ML4n88{,b,c}*.json`, `results/stiffness/verify_ML4n94_pre.*`.
- Mesh costs: `results/cost_ML4n88_94_N78.*`, `results/cost_ML4n88_CH59*.*`, `results/cost_ML4n88{b,c}_CH59.*`, `results/cost_ML4n94_CH59.*`, `results/cost_ML5n129_{N78,A91}.*`, `results/cost_p4_score_exact.json`, `results/cost_table_F19.json`.

## F20. Wider degree-5 sweep: ML5n129q (proven) is 7–14% cheaper than ML5n129; degree 4 stays cheapest down to about 1e-9

This follows up the first F19 open item: more starts per degree-5 space, every valid solution scored, the unsearched enriched spaces, and score annealing with the stiffness rule in the loop.

**One pattern per space is forced.** In every degree-5 space of the scan (`results/p5_pm_scan.jsonl`) the character filter admits exactly one orbit pattern. The permutation characters of the five interior stabilizers of S4 (S4, S3, the non-normal Klein group, ⟨(12)⟩, 1) are linearly independent, as are those of the face orbits under S3, so the space's character fixes the orbit multiset. A "wider pattern" search therefore means more starts and more spaces, not other patterns of one space.

**Sweep** (`results/p5_sweep_run.sh`; `maxmin.py`, seed ranges disjoint from F16; then `p6_anneal_margin.py` on the best non-positive solutions, `results/p5_anneal_margin_sweep{,2}.sh`):

| Space | Nodes | Starts | Exact | Valid (push) | Best margin after margin anneal | F16 (20k starts) |
|---|---:|---:|---:|---:|---:|---|
| U(5,6,7,8) | 129 | 200k | 1,211 | 131 | | 109 exact, 12 valid |
| U(5,6,7,9) | 150 | 200k | 267 | 2 | | 33 exact, 1 after anneal |
| U(5,7,7,8) | 135 | 200k | 941 | 0 | −0.0141 (6 families) | −0.014 |
| U(5,7,8,9) | 180 | 200k | 109 | 0 | −0.0027 (2 rounds) | not run |
| **U(5,7,7,9)** | 156 | 100k | 87 | 0 | **+0.024** (#60), +0.013 (#64) | not run |
| U(5,6,8,9) | 174 | 100k | 68 | 0 | +0.012 (#44) | not run |
| U(5,7,8,8) | 159 | 100k | 294 | 0 | −0.053 | not run |

U(5,7,7,8) stops at exactly −0.0141 from every one of its 6 most distinct families (941 solutions), so that value looks like a real barrier, not a search failure. U(5,7,7,9) and U(5,6,8,9) give the first positive solutions in those spaces.

**Bug fixed: canonical parameters.** Margins see only barycentric positivity, so a margin walk can drift to an equivalent parametrization that `OrbitType.check` rejects (an E orbit with t > 1/2 is the same nodes as 1 − t; F18 hit this once by hand). All 8 positive U(5,7,7,9) points first failed with "position". `maxmin.canonicalize` now maps each failing orbit to a permuted representative that passes, without changing the node set. It is applied before every validity check in `maxmin.py` phase 2, `p6_anneal_margin.py` and `screen_score.py`.

**The same bug in the searches (GitHub issue 15, @financeprofessormckee).** That fix left out `mlsearch.py` and `patternrun.py`, which still rejected such points as "position". `canonicalize` now lives in `mlsearch.py`, `Problem.valid` uses it, and both searches store canonical parameters (`src/canonical_test.py`). Only the E orbit was affected: the checks of all other types already accept every equivalent parametrization.

**A second false rejection (GitHub issue 19, fix in PR 20, @JfowlerSIAI).** `OrbitType.check` also rejected every I12 orbit (a, a, b, c) with a within 1e-6 of 1/4, although only b = c = 1/4 makes such an orbit collapse. Canonicalizing cannot help, since a is the same in every parametrization. The extra test is gone; the three coordinate gaps remain. No archived result changes: of the 117,130 I12 orbits in the archived points, 16 have |a − 1/4| ≤ 1e-6, and all 16 have b ≈ 1/4 as well, so they are still rejected.

Replaying the archived "position" rejections:
- *Pattern runs.* The 21 in `p4_n60_all.jsonl` are the known ML4n60 solution, so F5's 49 hits of 3,000 are really 70. The 29 in `p5_U5578_pat1.jsonl` lie on two solution curves that the accepted points already sample (F6 traced one of them; none of the 51 points is off both).
- *`maxmin.py` runs from before the fix (F16, F18, and the F20 sweep of U(5,6,7,8) and U(5,6,7,9)).* These hid 1,010 valid solutions, 854 at degree 4 and 156 at degree 5, so the "Valid" columns there are too low by roughly 40-110% (U(4,5,6,7): 72 + 51; U(4,6,6,7): 54 + 47; U(5,6,7,8): 131 + 143). No space changes from "no valid solution" to having one.
- *Scores of the hidden solutions* (`results/p4_screen_{4557,4567,4667}_canon.jsonl`, `results/p5_sweep_screen_5678_canon.jsonl`; exact integration, not annealed). In U(4,5,5,7), U(4,6,6,7) and U(5,6,7,8) none beats the solution picked at the time (349.0, 153.8 and 642 against 349, 115 and 640). In **U(4,5,6,7), #970 scores 114.7 at kh = 3**, against 191 for #616 (ML4n88) and 154 for ML4n88b, the best later element of that space. Its kh = 1 score is 3.2, against 1.5 for ML4n88 and 0.79 for ML4n88d. So it is a new start for annealing, not a replacement. The other 737 hidden solutions are not scored.

The remaining "position" rejections in searches are of stiffness rules, which have no E orbits.

**Scoring every valid solution** (`screen_score.py`, 40-digit stiffness, exact integration; `results/p5_sweep_screen_*.jsonl`). U(5,6,7,8)'s 131 valid solutions span scores (kh = 3) 640–1,156. The best, #26, scores 640 against ML5n129's 652, and the best kh = 1 score is 4.5 against 6.0. So 10× more starts give at most 2% at kh = 3. ML5n129 was already near the top of its space. U(5,6,7,9)'s best scores 901. U(5,7,7,9) has e(kh=3) = 1.4–6.9e-7, 5–20× below ML5n129, but λ_max of 3e5–3e9 at the margin-push end points. U(5,6,8,9) has e(kh=3) ≈ 2.6e-6, about ML5n129's, with 624 unknowns per cell, so it cannot win and was not annealed further.

**Float noise at small kh.** `p6_anneal.py` builds the stiffness from the float Vandermonde. At degree 5 its roundoff in e(kh) is about 2–4e-10. That is below 1% at kh ≥ 1.5 for ML5n129, but at kh = 1.25 the same point gives e = 1.5e-10 with 1 BLAS thread, 2.4e-10 with 4 and 4.2e-10 with the default. The 40-digit value is 2.5e-10. An anneal on kh = 1.25 partly optimizes this noise: one run reported a score of 19.4 for a point whose true kh = 1.25 score is 11.4. `src/hp_score.py` re-scores points with the 40-digit stiffness (exact or with a rule). Every number below comes from it, not from the anneal logs.

**Score annealing with the A91 rule in the loop** (`results/p5_anneal_score{,15}.sh`, Cubature Atlas 91-point degree-11 rule, floor 5e-4; `results/p5_hpscore_A91.jsonl`). Scores n_cell·√λ_max·e(kh)^(2/5), all with A91:

| Point | λ_max·h² | kh = 1.25 | kh = 1.5 | kh = 2 | kh = 3 |
|---|---:|---:|---:|---:|---:|
| ML5n129 | 39,593 | 12.3 | 21.3 | 88.0 | 529 |
| **ML5n129q** (ML5n129, kref 1.5, 2) | 37,286 | 13.3 | 23.5 | **75.8** | 486 |
| ML5n129r (sweep #456, kref 1.25, 1.5) | **32,981** | **11.0** | **19.3** | 82.0 | 488 |
| sweep #26, #456, #278 annealed (kref 1.5, 2) | 36–40k | 13.0–13.8 | 22.8–24.4 | 75.9–77.3 | 483–498 |
| sweep #456, #26 as found | 46–49k | 14.1–15.8 | 24.6–28.2 | 79.8–87.1 | 537–546 |

All four kref = (1.5, 2) anneals reach the same score, about 76, from different starts (ML5n129 and sweep #26, #456, #278), so this looks like the optimum of the family for that objective.

**U(5,7,7,9) annealing** (exact stiffness, kref 2, 3; `results/p5_anneal_score_5779.sh`, `p5_anneal_5779_round2.sh`). #64 reaches λ_max 2.38e5 with e(kh=3) = 2.05e-7, a kh = 3 score of 575 against ML5n129's 652. A second round on λ_max alone gives 2.27e5, and a longer score run gives no further gain, so λ_max stays 5× ML5n129's. Saved as candidate ML5n156a (numerical, not certified).

**Mesh test** (`cost_compare.py --solver lanczos`, 11 Dirichlet modes, cost = cells·nodes²·√λ_max):

| Element | Stiffness | N = 3 | N = 4 | N = 5 | N = 6 |
|---|---|---|---|---|---|
| ML5n129 | A91 | 6.87e-6, 1.57e9 | 3.00e-7, 5.0e9 | 2.45e-8, 1.23e10 | 2.80e-9, 2.56e10 |
| **ML5n129q** | A91 | 6.34e-6, 1.55e9 | 2.59e-7, 4.9e9 | 1.94e-8, 1.20e10 | **2.02e-9**, 2.49e10 |
| ML5n129r | A91 | 6.98e-6, 1.45e9 | 3.08e-7, 4.6e9 | 2.56e-8, 1.13e10 | 3.00e-9, 2.34e10 |
| ML5n156a | exact | 3.60e-7, 5.7e9 | 2.16e-8, 1.80e10 | 2.97e-9, 4.42e10 | |

(error, cost). ML5n156a's error at N = 3 is 19× below ML5n129's, but its cost at equal error is higher everywhere, because λ_max is 5× higher and the cell has 33% more unknowns.

**Cost at equal accuracy** (`cost_table.py`, `results/cost_table_F20.json`; * = extrapolated):

| Error | ML5n129 | ML5n129 + A91 | **ML5n129q + A91** | ML5n129r + A91 | ML5n156a | ML4n88c + CH59 |
|---|---:|---:|---:|---:|---:|---:|
| 1e-6 | 3.9e9 | 3.2e9 | 3.0e9 | 3.0e9 | 4.3e9 | **1.5e9** |
| 1e-7 | 9.2e9 | 7.4e9 | 6.8e9 | 6.9e9 | 9.6e9 | **3.6e9** |
| 1e-8 | 2.2e10 | 1.7e10 | 1.5e10 | 1.6e10 | 2.6e10 | **9.3e9** |
| 5e-9 | 2.8e10 | 2.1e10 | 1.9e10 | 2.0e10 | 3.5e10 | **1.3e10*** |
| 2e-9 | 4.0e10 | 2.9e10* | 2.5e10* | 2.7e10* | 5.3e10* | **2.1e10*** |
| 1e-9 | 5.1e10 | 3.6e10* | **3.1e10*** | 3.4e10* | 7.2e10* | **3.1e10*** |

The kh = 1.5 score ranked ML5n129r above ML5n129q, but on the mesh ML5n129q is slightly cheaper through N = 6, where the 11 modes sit near |k|h ≈ 1.8. The two differ by under 10%, about the resolution of this comparison.

**ML5n129q** (U(5,6,7,8), pattern as ML5n129; ML5n129 annealed on kref 1.5, 2 with A91 in the loop) is proven:
- **Krawczyk:** passes (radius 1e-30); minimum weight ≥ 5.93e-5 (× n = 0.0077); all coordinates > 0.
- **Unisolvence:** U (≤ 8.4e-9) and the 33-dimensional face trace (≤ 2.6e-11).
- **Independent checks** (`verify.py`): exactness 1.1e-15; unisolvence ratio 1.6e-8; minimum node distance 0.096.
- **With A91:** C6–C8 pass (exactness 3.9e-16, nullity 1); Bloch λ_max 37,286, e(kh=3) 2.68e-6.

**Consequence (extends F19).**
- ML5n129q + A91 is the cheapest degree-5 element: 7–14% below ML5n129 + A91 at every error, and 1.3–1.6× below ML5n129 with exact stiffness.
- It does not change the ranking. ML4n88c + CH59 stays 1.6–2× cheaper from 1e-6 to 5e-9, and the two meet near 1e-9 (both about 3.1e10, extrapolated), where F19 put the crossover.
- More starts and the enriched spaces did not give a better degree-5 element. U(5,6,7,8) has been searched about 10× more thoroughly, and its best solutions score within 2% of ML5n129. The enriched spaces either have no positive solution (U(5,7,7,8), U(5,7,8,9), U(5,7,8,8)), lose on cell size (U(5,6,7,9), U(5,6,8,9)), or trade a much smaller error constant for a 5× larger λ_max (U(5,7,7,9)).

Lessons:
1. At degree 5, small-kh objectives need 40-digit stiffness or a stiffness built without the float Vandermonde inverse; otherwise annealing chases roundoff.
2. The cheapest degree-5 improvement came from annealing with the stiffness rule in the loop (×0.86 in score, 7–14% in cost), not from more starts.

Files:
- Code: `src/hp_score.py`; `src/maxmin.py` (`canonicalize`, used in phase 2), `src/p6_anneal_margin.py` and `src/screen_score.py` (canonicalize before `valid`).
- Sweeps: `results/p5_sweep_run.sh`, `results/p5_sweep_{5678,5679,5778,5789,5779,5689,5788}.{json,log}`, `results/p5_sweep_5778_diverse.json`.
- Margin anneals: `results/p5_anneal_margin_sweep{,2}.sh`, `results/p5_sweep_anneal_margin{,2,3}.{json,log}`, `results/p5_sweep_anneal_margin_{5779,5689,5789_best}.json`.
- Scores: `results/p5_sweep_screen_{5678_5679,5779,5689}.{jsonl,log}`, `results/p5_hpscore_{A91,5779,5779b}.jsonl`.
- Score anneals: `results/p5_anneal_score{,15}.sh`, `results/p5_scoreq{,15}_*.{json,log}`, `results/p5_anneal_score_5779.sh`, `results/p5_anneal_5779_round2.sh`, `results/p5_score_5779_*.{json,log}`, `results/p5_bloch_5779_64b.*`.
- Elements: `results/elements/ML5n129q*.json` (proven), `results/elements/ML5n129r.json` and `results/elements/ML5n156a.json` (numerical), `results/p5_ML5n129{q,r}.jsonl`, `results/p5_ML5n156a.jsonl`; `results/stiffness/verify_ML5n129q_A91.json`.
- Mesh costs: `results/cost_ML5n129{q,r}_A91.*`, `results/cost_ML5n156a.*`, `results/cost_table_F20.json`.

## F21. Stiffness-rule families scored for dispersion, direct degree-15/16 search, and ML6n298 vs ML6n272 at N = 4 (numerical)

This follows up the F17 open item. Every published or found rule is already at, or within noise of, the best point of its solution family. Direct search finds new degree-16 configurations (246 and 248 points) but none smaller or better than q244, and nothing new at degree 15. At N = 4, ML6n298 + CH209 stays cheapest at degree 6.

**Tool.** `src/stiffness_family.py` works on the C8 solution family through a rule:
- `trace` walks a one-parameter family in both directions by predictor-corrector (tangent = null vector of the C8 Jacobian, Gauss–Newton correction) and scores every step.
- `opt` minimizes the score over a family of any dimension by compass search in the tangent space, projecting each trial back onto the family.

The score is the F19 guarded score n_cell·√λ_max·e^(2/p) with e = max_k e(k)·(k_last/k)^(2p) over kref = (2, 3). The Lagrange coefficients V⁻¹ are computed once in 40 digits. Gradients at the rule points are then evaluated in double-double arithmetic, which agrees with the all-40-digit stiffness to the last bit (`check` mode) and takes 6 s instead of 50 s per rule at degree 6.

**Bug fixed: points off the plane Σl = 1.** The 40-digit paths (`fem_test.reference_matrices_hp`, `stiffness_verify.lagrange_gradients_hp`) built Decimal barycentric rows with `repr()`, so the four coordinates summed to 1 only to about 1e-17. The spaces mix monomial degrees (U(6,7,9,11) has degrees 6–11), and |V⁻¹| reaches 1.3e10 at degree 6. Off the plane, the monomial expansion of a Lagrange function is not that function, so the 1e-17 offset moved Lagrange gradients by about 1e-9 and the ML6n272 + q208 stiffness by 5e-11 relative. `fem_test.bary_decimal` now takes l1, l2, l3 as exact binary values and sets l0 = 1 − l1 − l2 − l3 exactly. Effect on earlier numbers:
- ML6n272 + q208: e(kh=2) changes by 0.6% and e(kh=3) is unchanged.
- ML5n129q: exact and A91 errors change by under 1% even at kh = 1.25 (`results/stiffness/fam/plane_fix_ML5n129q.json`).

So no earlier conclusion moves.

**Eigensolver floor at degree 6.** The dense Bloch eigensolve has an absolute error of about ε·λ_max, so e(kh) cannot be resolved below about ε·λ_max/k². For ML6n272 that is 2e-11 at kh = 1.5. Along a family, e(kh=1.5) scatters between 1.2e-11 and 4.4e-11 for nearly identical rules, and e(kh=2) scatters by about 1.5%. Degree-6 scores therefore use kref = (2, 3) only, and score differences under about 1% are noise.

**Families** (`results/stiffness/fam/`):

| Element | Family through | Dim. | Score range on the family | Best point | Published / F17 rule |
|---|---|---:|---|---|---|
| ML4n72 | q55, (1,3,1,3,0) | 1 | 321–326 (every kh from 1 to 3 within 1.5%) | interior end, 321 | q55: 323 |
| ML4n72 | CH59, (1,4,1,3,0) | 3 | 348 → 324 | a weight → 0 (toward 55 points) | CH59: 348 |
| ML6n272 | CH209, (1,4,2,11,2) | 1 | 3,531–4,097 | centroid weight → 0, i.e. q208 | q208: ≈3,540; CH209: 3,713 |
| ML6n298 | CH248 (degree 16), (0,8,2,11,3) | 11 | 5,901 → 3,165 (65 compass steps) | a weight → 0 | CH209 (isolated): **2,753** |
| ML6n311b | q244, (0,7,2,11,3) | 1 | 6,508–6,677 | q244 itself | q244: 6,508 |
| ML6n311b | CH248, (0,8,2,11,3) | 3 | 7,373 → 6,508 | ties q244 | q244: 6,508 |

- The ML4n72 55-point family runs between two points where an I12 orbit touches a face. Along it λ_max falls from 9,957 to 8,701 while e(kh=3) rises from 1.97e-4 to 2.14e-4, so the score hardly moves. q55 is within 0.7% of the family optimum, and the F17 rule stands.
- For ML6n272, the 209-point family is monotone: the score falls toward the end where the centroid weight vanishes, which is F17's q208.
- For ML6n298, the C8 system is all of P_15 (54 equations), so CH209 is isolated. The best member of the 11-dimensional degree-16 family through CH248 is still 15% worse.
- At degree 16, both families return to q244.

So for every element, the best stiffness rule found by scoring is the one F17 already used.

**Direct search at degree 15/16.**
- *Plain random starts.* `stiffness_search.py` in CH209's own configuration (1,4,2,11,2) with 5,000 starts for ML6n298 finds no exact solution (best residual² 6.8e-9). A 60,000-start run for ML6n272 was stopped after 70 min without reporting.
- *Why.* At CH209 the C8 Jacobian has condition number about 1.4e7. LM reconverges to CH209 from every position perturbation of 1e-4, from about half of 3e-3 perturbations with 2,000 iterations, and from none of 1e-2 perturbations. Plain Newton from a 1e-2 perturbation diverges on its first step, and a Newton homotopy F(z) = (1−t)·F(z0) fails from every start tried (perturbations 0.01–0.1 and random). The basin of each rule is therefore about 0.003 wide in 53–62 dimensions, which no random start reaches.
- *Seeded neighbor search.* `src/stiffness_neighbors.py` searches every configuration within two orbit removals and one addition of the seeds (CH209, q208, CH248, q244), with params ≥ equations. Each start keeps the surviving seed orbits, draws the added ones at random, perturbs positions by 3e-4–3e-3, re-solves the weights and runs 1,500 LM iterations.
  - ML6n298 (seeds within 180–209 points): 8 configurations, 196–209 points, 240 starts each. Nothing new: the only rule found is CH209 itself, reached from q208's geometry. The best residual² elsewhere is 6e-12 (207 points).
  - ML6n283 (seeds CH248 and q244, 215–248 points): 28 configurations, 225–248 points. Nothing below 244 points. Besides q244's configuration and CH248's, it finds exact, positive, interior, spurious-free rules in three configurations that elimination never reached:
    - 245 points, (1,7,2,11,3): 50 distinct solutions, a slack-2 family that contains q244 plus a centroid;
    - **246 points, (0,6,3,11,3)**: 9 solutions;
    - **248 points, (0,5,2,12,3)**: 3 solutions, 62 parameters, isolated.

    These are the first degree-16 rules found by direct search rather than by elimination. Scored on ML6n311b (`src/stiffness_nbscore.py`, up to 12 per configuration), every one of them is within 1% of q244: 6,489–6,579 against 6,508. That is inside the noise, so q244 stays the rule of choice (fewest points).
  - On ML4n72 the same tool refinds the unique 54-point rule in its configuration within 400 starts.

No rule smaller than F17's q208 (degree 15) or q244 (degree 16) was found, and none of the new degree-16 configurations scores better. Smaller symmetric rules are not excluded. Random and locally seeded starts cannot reach them, and a search that could would need a globally convergent method, such as a certified homotopy over the configuration's polynomial system.

**ML6n298 vs ML6n272 at N = 4** (`cost_compare.py --solver lanczos`, 11 Dirichlet modes, 384 cells; these runs predate the plane fix, which changes errors at this level by well under 1%):

| Element | Stiffness | N = 3 error | N = 4 error | Rate 3→4 | λ_max, N = 4 | Cost, N = 4 (stored matrix) |
|---|---|---:|---:|---:|---:|---:|
| ML6n298 | exact | 1.86e-6 | 7.38e-8 | 11.2 | 3.49e6 | 6.4e10 |
| ML6n298 | CH209 | 4.88e-7 | 2.06e-8 | 11.0 | 2.10e6 | 4.9e10 |
| ML6n272 | exact | 2.77e-7 | 9.51e-9 | 11.7 | 9.20e6 | 8.6e10 |
| ML6n272 | q208 | 2.54e-7 | 8.48e-9 | 11.8 | 7.51e6 | 7.8e10 |

**Matvec cost models.** `cost_table.py --matvec`:
- *dense* (default, as before): a stored element matrix, n² per element and step. A quadrature rule only changes accuracy and λ_max, not the matvec.
- *quad*: matrix-free quadrature, 6·nq·n per element and step (gradients at the nq points, then the transpose). That is 6·209/298 = 4.2× (ML6n298 + CH209) and 6·208/272 = 4.6× (ML6n272 + q208) the stored-matrix work. Stored matrices are therefore the cheaper choice whenever their memory (n² doubles per element, or 6 reference blocks for affine cells) is affordable. In the quad model the rule's point count enters the cost directly.

Cost at equal error (`results/cost_table_F21_{dense,quad}.json`; * = extrapolated):

| Error | ML6n298 + CH209 (dense) | ML6n272 + q208 (dense) | ML6n272 exact (dense) | Ratio, dense | Ratio, quad |
|---|---:|---:|---:|---:|---:|
| 2e-7 | **2.1e10** | 2.7e10 | 3.0e10 | 1.24 | 1.36 |
| 1e-7 | **2.8e10** | 3.4e10 | 3.8e10 | 1.22 | 1.33 |
| 5e-8 | **3.6e10** | 4.3e10 | 4.9e10 | 1.20 | 1.30 |
| 2e-8 | **5.0e10*** | 5.8e10 | 6.7e10 | 1.17 | 1.27 |
| 1e-8 | **6.4e10*** | 7.4e10 | 8.5e10 | 1.14 | 1.25 |

(Ratio = ML6n272 + q208 cost / ML6n298 + CH209 cost.)

**Consequence (settles the F17 ranking).**
- With quadrature stiffness, ML6n298 + CH209 is the cheapest degree-6 element down to the finest measured error, about 2e-8. It is 1.14–1.24× cheaper than ML6n272 + q208 with stored element matrices, and 1.25–1.36× cheaper with matrix-free quadrature. Its lead over ML6n272 with exact stiffness is 1.32–1.42×.
- Including the quadrature matvec does not change the ranking: the two rules have nearly the same point count, and the smaller ML6n272 cell is outweighed by its 3.6× larger λ_max.
- The lead narrows because ML6n272 converges faster (rate 11.8 against 11.0). With cost ∝ h⁻⁴ the ratio falls by about 6% per decade of error, so the two would meet near 1e-10 to 1e-11 (extrapolated from one mesh pair). N = 5 (below) revises this: the gap narrows more slowly.

**N = 5** (750 cells, about 150k unknowns; run after the plane fix):

| Element | Stiffness | N = 5 error | Rate 4→5 | λ_max, N = 5 | Cost, N = 5 (stored matrix) |
|---|---|---:|---:|---:|---:|
| ML6n298 | exact | 5.56e-9 | 11.6 | 5.49e6 | 1.6e11 |
| ML6n298 | CH209 | 1.57e-9 | 11.5 | 3.31e6 | 1.2e11 |
| ML6n272 | exact | 6.72e-10 | 11.9 | 1.44e7 | 2.1e11 |
| ML6n272 | q208 | 5.94e-10 | 11.9 | 1.17e7 | 1.9e11 |

Cost at equal error from N = 3–5 (`results/cost_table_F21_N5_{dense,quad}.json`; * = extrapolated past N = 5):

| Error | ML6n298 + CH209 (dense) | ML6n272 + q208 (dense) | Ratio, dense | Ratio, quad |
|---|---:|---:|---:|---:|
| 1e-8 | **6.4e10** | 7.4e10 | 1.16 | 1.26 |
| 5e-9 | **8.1e10** | 9.3e10 | 1.15 | 1.25 |
| 2e-9 | **1.1e11** | 1.3e11 | 1.14 | 1.24 |
| 1e-9 | **1.4e11*** | 1.6e11 | 1.13 | 1.23 |
| 1e-10 | **3.2e11*** | 3.5e11* | 1.10* | 1.19* |

- ML6n298 + CH209 stays cheapest through the measured range (now down to about 2e-9), under both cost models.
- The rate gap halved from N = 3→4 to N = 4→5 (11.5 against 11.9, was 11.0 against 11.8): CH209's N = 3 error was still pre-asymptotic. The dense ratio now falls about 3% per decade, not 6%. It is 1.10 at 1e-10 (extrapolated), and a straight-line extrapolation puts the crossover near 1e-13, below double-precision reach for these modes. The 1e-10 crossover predicted from N = 3–4 does not hold.
- With matrix-free quadrature the ratio stays at 1.19–1.26 throughout.

Lessons:
1. Search the stiffness-rule families but do not expect much: at degrees 4–6 every family studied is flat (≤ 2%) or monotone toward a rule already found by elimination. The rule's effect on the score comes from which rule, not where on its family.
2. Barycentric points for high-precision evaluation must lie exactly on Σl = 1 when the space mixes monomial degrees.
3. At degree 6, dispersion errors below about ε·λ_max/k² are eigensolver noise; use kh ≥ 2 there.

Files:
- Code: `src/stiffness_family.py`, `src/stiffness_neighbors.py`, `src/cost_table.py` (`--matvec`), `src/fem_test.py` (`bary_decimal`, `plane`), `src/stiffness_verify.py` (`plane`).
- Families: `results/stiffness/fam/{ML4n72_q55_trace,ML4n72_ch59_opt,ML6n272_ch209_trace,ML6n298_ch248_opt,ML6n298_ch248_opt2,ML6n311b_q244_trace,ML6n311b_ch248_opt}.json` (and `.log`, best-point rule JSONs `*_<name>.json`), `score_ML6n298_CH209.json`, `check_ML6n272_q208.{json,log}`, `plane_fix_ML5n129q.json`.
- Direct search: `results/stiffness/fam/{nb,nb2}_ML6n298.{json,log}`, `results/stiffness/fam/nb2_ML6n283.{json,log}`, `results/stiffness/fam/nb2_ML6n283_scores_ML6n311b.{jsonl,log}`, `results/stiffness/fam/ML6n283-nb-q{244-1,248-0,248-2}.json` (best scored rules; q248-0 is the isolated (0,5,2,12,3) rule), `results/stiffness/fam/hitrate_272_209.log`; `src/stiffness_nbscore.py`.
- Mesh costs: `results/cost_ML6n{298,272}_N34.{json,log}`, `results/cost_ML6n298_CH209_N34.*`, `results/cost_ML6n272_q208_N34.*`, `results/cost_table_F21_{dense,quad}.json`; N = 5: `results/cost_ML6n{298,272}_N5.*`, `results/cost_ML6n298_CH209_N5.*`, `results/cost_ML6n272_q208_N5.*`, `results/cost_table_F21_N5_{dense,quad}.json`.

## F22. One degree-4 element for the whole error range: ML4n88d + q59b (proven); the degree-4/5 crossover moves from ~1e-9 to between ~5e-12 and ~1e-13

This follows up the F19 open item:
- a single element that is close to the best throughout;
- the degree-4/5 crossover, measured with degree-4 meshes at N ≥ 10 and degree-5 meshes at N ≥ 7.

**Band objective.** `p6_anneal.py --objective band` minimizes the worst ratio max_j s_j/r_j:
- s_j is the score n_cell·√λ_max·e_j^(2/p) at kh = k_j;
- r_j is the best known score there (`--refs`);
- `--bandq q` uses the q-power mean of the ratios instead of the max.

Each e_j is guarded by its neighbour, max(e(k_j), e(k_{j−1})·(k_j/k_{j−1})^(2p)), so a sign change of the dispersion error between two listed kh cannot fake a small score. `stiffness_family.py opt --refs` minimizes the same objective over a stiffness rule's solution family at fixed nodes. Alternating the two brings the rule's family parameters into the optimization, as the open item proposed.

References (40-digit, `hp_score.py`, `results/p4_hpscore_band_refs_*.jsonl`), guarded scores at kh = 1.25, 1.5, 2, 2.5, 3:

| Element | kh = 1.25 | 1.5 | 2 | 2.5 | 3 | Worst ratio |
|---|---:|---:|---:|---:|---:|---:|
| ML4n88 + CH59 | 2.00 | 4.72 | 19.4 | 57.8 | 136 | 1.45 |
| ML4n88b + CH59 | 3.52 | 7.29 | 21.2 | **45.5** | **94.7** | 2.24 |
| ML4n88c + CH59 | **1.57** | **3.25** | **16.4** | 53.2 | 129 | 1.36 |
| ML4n94 exact | 5.13 | 10.6 | 33.2 | 76.3 | 140 | 3.27 |

- ML4n88b's raw kh = 2.5 score is 34.9; the guard lifts it to 45.5.
- kh = 4 was dropped. Scores there are about 100× larger and outside the asymptotic regime.
- ML4n94 leads at no kh, although it is cheapest on the mesh at 1e-4–1e-5. Those errors come from N = 2–3, beyond what the Bloch score sees.

**Anneals** (U(4,5,6,7), floor 5e-4, 4 walkers × 2000 steps; `results/p4_anneal_band{,2}.sh`):

| Step | Start | Stiffness | Worst ratio |
|---|---|---|---:|
| node anneal | ML4n88c / ML4n88b / ML4n88 | CH59 | 1.295 / 1.293 / 1.290 |
| node anneal, q = 8 | ML4n88c | CH59 | 1.335 (power mean 1.169) |
| rule family opt (2-dim) | ML4n88b-start point | CH59 family | 1.256 |
| node anneal | the three anneal points | tuned rule | 1.2455–1.254 |
| rule family opt | best point (ML4n88c start) | tuned rule | **1.244** |

- With CH59 itself, all three starts stop at about the same worst ratio, 1.29.
- At the optimum the ratio is the same, about 1.24, at both ends of the band (kh = 1.25–1.5 and kh = 3). At kh = 2 it is 0.75: the element is 25% better than ML4n88c there.
- On a 9-point kh grid from 1 to 3, e/k⁸ rises smoothly from 2.6e-9 to 8.6e-9, so the anneal did not exploit a sign change.
- So a single element is about 1.24× the per-kh best somewhere in the band. The q = 8 point shows the trade: 1.09 at small kh costs 1.335 at kh = 3.
- Optimizing over the rule's family gains 3–4%. That fits F21: these families are flat.

**ML4n88d** (U(4,5,6,7), pattern as ML4n88; the ML4n88c-start point after the second node anneal) is proven:
- **Krawczyk:** passes (radius 1e-30); minimum weight ≥ 2.215e-4 (× n = 0.0195); all coordinates > 0.
- **Unisolvence:** U (≤ 2.5e-10) and the 25-dimensional face trace (≤ 2.0e-12).
- **Independent checks** (`verify.py`): exactness 1.2e-15; unisolvence ratio 3.9e-7; minimum node distance 0.112.

**q59b** (`results/stiffness/ML4n88d-stiffness-q59b.json`) is the member of CH59's (1,4,1,3,0) family found by the second rule optimization.
- It passes C6–C8 on ML4n88d (`stiffness_verify.py`): exactness 1.4e-16, nullity 1, minimum weight × n 0.112.
- Its smallest barycentric coordinate is 6.7e-6: one interior orbit has almost reached a face, the end of the family.
- On ML4n88d, Bloch λ_max is 3,415 with q59b, against 3,669 with CH59 and 6,468 with exact stiffness.

**Mesh test** (`cost_compare.py --solver lanczos`, 11 Dirichlet modes; `cost_ML4n88d_q59b{,_N910}.json`), (error, cost):

| N | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| ML4n88d + q59b | 2.7e-3, 4.3e7 | 5.3e-6, 6.9e8 | 7.7e-8, 3.5e9 | 8.4e-9, 1.11e10 | 1.44e-9, 2.71e10 |

Cost at equal error (`results/cost_table_F22_band.json`; * = extrapolated; best per row in bold):

| Error | ML4n94 | ML4n88b + CH59 | ML4n88c + CH59 | ML4n88 + CH59 | ML4n88d + q59b | ML4n88d / best |
|---|---:|---:|---:|---:|---:|---:|
| 1e-4 | **1.7e8** | 1.9e8 | 2.4e8* | 2.2e8 | 2.0e8 | 1.16 |
| 1e-5 | **3.8e8** | 4.6e8 | 6.0e8* | 6.2e8 | 5.3e8 | 1.39 |
| 1e-6 | 2.4e9 | 1.30e9 | 1.5e9 | 1.6e9 | **1.28e9** | 0.99 |
| 2e-7 | 6.1e9 | 3.1e9 | 2.8e9 | 3.2e9 | **2.4e9** | 0.87 |
| 1e-7 | 8.9e9* | 4.6e9 | 3.6e9 | 4.2e9 | **3.2e9** | 0.88 |
| 1e-8 | 3.2e10* | 1.9e10* | **9.3e9** | 1.1e10 | 1.0e10 | 1.09 |
| 2e-9 | 7.9e10* | 4.8e10* | **2.1e10** | 2.2e10 | 2.3e10 | 1.08 |
| 1e-9 | 1.2e11* | 7.2e10* | 3.0e10 | **2.9e10** | 3.3e10* | 1.12 |

- ML4n88d + q59b is the cheapest element from 1e-6 to 1e-7, 11–13% below the previous best there.
- From 1e-6 to 1e-9 it is within 12% of the best everywhere.
- Within U(4,5,6,7) it is within 16% at every error, 1e-4 included.
- Only ML4n94 (U(4,6,6,7), exact stiffness) beats it by more: 1.39× at 1e-5, in ML4n94's pre-asymptotic band.
- Below 1e-8, using one element per error band (ML4n94, then ML4n88d, then ML4n88c or ML4n88 + CH59) is still about 10% cheaper than ML4n88d alone.

**Crossover meshes** (`results/crossover_F22{,b}.sh`). N = 12 at degree 4 is 479k unknowns and took about 45 min with plain Lanczos. (error, cost):

| Element | N = 9 | N = 10 | N = 11 | N = 12 |
|---|---|---|---|---|
| ML4n88c + CH59 | 2.59e-9, 1.86e10 | 1.13e-9, 2.84e10 | 5.31e-10, 4.15e10 | 2.67e-10, 5.88e10 |
| ML4n88 + CH59 | 3.01e-9, 1.81e10 | 1.12e-9, 2.77e10 | 4.64e-10, 4.05e10 | 2.13e-10, 5.74e10 |

| Element | N = 5 | N = 6 | N = 7 | N = 8 | N = 9 |
|---|---|---|---|---|---|
| ML5n129q + A91 | 1.94e-8, 1.20e10 | 2.02e-9, 2.49e10 | 5.29e-10, 4.62e10 | 1.60e-10, 7.89e10 | 5.49e-11, 1.26e11 |
| ML5n129q exact | 3.06e-8, 1.45e10 | 4.18e-9, 3.01e10 | 7.75e-10, 5.58e10 | 1.80e-10, 9.53e10 | 5.26e-11, 1.53e11 |

Rates between successive meshes:
- ML4n88c + CH59: 10.6 (6→7), then 7.7, 7.8, 7.9, 7.9, 7.9 (7→12). It has settled at 2p = 8.
- ML4n88 + CH59: 9.8, 9.7, 9.5, 9.4, 9.2, 8.9 (6→12). It is falling slowly toward 8.
- ML5n129q + A91: 12.4 (5→6), then 8.7, 9.0, 9.1 (6→9).
- ML5n129q exact: 10.9, 10.9, 10.9, 10.5 (5→9).

The degree-5 rate with A91 drops abruptly at N = 7, as ML4n88c's does at N = 8. In both cases the high early rate does not persist. One explanation, not checked mode by mode: the error is the maximum over 11 modes, and the quadrature and discretization terms of the worst mode cancel for a while. With exact stiffness, ML5n129q keeps a rate near 2p = 10. So at degree 5 it is the A91 rule, not the element, that holds the measured rate near 9 over N = 6–9.

Cost at equal error (`results/cost_table_F22_crossover.json`; * = extrapolated from the last two meshes):

| Error | ML4n88c + CH59 | ML4n88 + CH59 | ML5n129q + A91 | ML5n129q exact | Degree 5 / degree 4 (best of each) |
|---|---:|---:|---:|---:|---:|
| 1e-8 | **9.3e9** | 1.1e10 | 1.5e10 | 2.2e10 | 1.61 |
| 1e-9 | 3.0e10 | **2.9e10** | 3.4e10 | 5.1e10 | 1.17 |
| 5e-10 | 4.3e10 | **3.9e10** | 4.7e10 | 6.6e10 | 1.21 |
| 2e-10 | 6.8e10* | **5.9e10*** | 7.1e10 | 9.2e10 | 1.20 |
| 1e-10 | 9.7e10* | **8.1e10*** | 9.7e10 | 1.2e11 | 1.20 |
| 1e-11 | 3.1e11* | **2.3e11*** | 2.7e11* | 2.9e11* | 1.17* |
| 1e-12 | 9.9e11* | **6.3e11*** | 7.4e11* | 6.9e11* | 1.10* |
| 1e-13 | 3.2e12* | 1.8e12* | 2.0e12* | **1.7e12*** | 0.94* |

**Consequence (revises F19 and F20).**
- Degree 4 is cheaper than degree 5 at every measured error, by 1.17–1.21× between 1e-9 and 2e-10. At 2e-10 both sides are measured: ML4n88 + CH59 at N = 12 (2.1e-10) against ML5n129q + A91 between N = 8 and 9. F19 and F20 put the crossover near 1e-9, but they extrapolated degree 5 at its N = 5→6 rate of 12, which did not last.
- From 1e-9 to 1e-10 the ratio does not move. ML4n88 + CH59 (rate 8.9–9.4) and ML5n129q + A91 (9.0–9.1) converge at the same rate.
- **Bounds on the crossover:**
  - If both keep their last measured rates, ML5n129q with exact stiffness (rate 10.5) catches ML4n88 + CH59 near 1e-13.
  - If ML4n88 + CH59 drops to its asymptotic rate 8 right after N = 12, the crossover is near 5e-12. With cost ∝ N⁴, degree 4 against degree 5 is 2.65e11 against 2.87e11 at 1e-11, and 8.4e11 against 6.9e11 at 1e-12.
  - Either way the crossover is 2.5–4 decades below the earlier estimate, near the limit of what double precision can resolve for these eigenvalues.
- At degree 5, A91 is cheaper than exact stiffness down to about 5e-11. Below that, exact stiffness is cheaper because of its higher rate.
- Below 1e-9, the degree-4 element to use is ML4n88 + CH59: its high rate lasts longer than ML4n88c's.

Lessons:
1. Rates from two meshes are not safe to extrapolate when a stiffness rule is used. The measured rate changed by 3–4 within one mesh step (ML5n129q + A91 at N = 6→7, ML4n88c + CH59 at N = 7→8).
2. A minimax objective over kh finds a balanced element directly. Three starts reached the same value, and, as F21 predicted, the rule family added little.

Bug fixes:
- `z_to_element.py` now canonicalizes orbit parameters (F20 `maxmin.canonicalize`) before its validity check. Without this, the round-2 anneal point failed with "position".
- `stiffness_family.py` and `stiffness_nbscore.py` cached the 40-digit Lagrange coefficients by element file name only. A rewritten element file therefore silently reused the old coefficients (here a score of 1,122 instead of 1.245). The cache key now includes a hash of the file.

Files:
- Code: `src/p6_anneal.py` (`--objective band`, `--refs`, `--bandq`, `band_scores`), `src/stiffness_family.py` (`--refs`; content-keyed cache), `src/stiffness_nbscore.py` (cache), `src/z_to_element.py` (canonicalize).
- References and checks: `results/p4_hpscore_band_refs_{CH59,exact}.jsonl`, `results/p4_hpscore_band_c.jsonl`.
- Anneals: `results/p4_anneal_band{,2}.sh`, `results/p4_band_{c,b,0,c_q8}.{json,log}`, `results/p4_band2_{c,b,0}.{json,log}`.
- Rule: `results/stiffness/ML4n88d-stiffness-q59b.json`, `results/stiffness/fam/ML4n88d_ch59_band_opt{,_band}.json`, `results/stiffness/fam/ML4n88d_band_opt2{,_band}.{json,log}`, `results/stiffness/verify_ML4n88d.{json,log}`.
- Element: `results/elements/ML4n88d{,-hiprec,-certificate,-unisolvence-certificate}.json`, `results/p4_ML4n88d.jsonl`, `results/ML4n88d_F22.sh`, `results/ML4n88d_certify.log`. ML4n88e is the q = 8 point (numerical only): `results/elements/ML4n88e.json`, `results/p4_ML4n88e.jsonl`.
- Mesh costs: `results/cost_ML4n88d_q59b{,_N910}.*`, `results/cost_ML4n88c_CH59_N{910,11,12}.*`, `results/cost_ML4n88_CH59_N{910,11,12}.*`, `results/cost_ML5n129q_A91_N{7,8,9}.*`, `results/cost_ML5n129q_exact_N{56,7,8,9}.*`, `results/crossover_F22{,b}.sh`, `results/crossover_F22.times`, `results/cost_table_F22_{band,crossover}.json`.

## F23. A degree-11 stiffness rule that keeps ML5n129q's mesh rate above 11: q122 (verified); degree 5 beats degree 4 below about 3e-11

This follows up the F22 open item: a degree-5 stiffness rule that keeps ML5n129q's rate near 2p = 10, where A91 holds it at 9.

**Tool: signed dispersion error below the double floor** (`src/bloch_hp.py`). F21's double-precision Bloch eigenvalues bottom out at about ε·λ_max. At kh ≤ 1.25 that floor is about the size of the error of a degree-5 element.
- The Bloch operator is assembled in double-double, and the lowest eigenvalue is refined by a 50-digit Rayleigh quotient. This gives the signed error δ = λ/k² − 1.
- The rule weights and points are themselves inexact at ~1e-16. That leaves a k-independent δ of about 3e-16, which is measured at kh = 0.1 and subtracted per direction.
- The result agrees with double eigh to ~1e-13 at kh = 3 and reproduces F20's A91 e(3) = 2.676e-6.
- Rate objective: score = n·√λ_max·C^(2/p), where C is the worst |δ|/kh¹⁰ over 14 directions (all of them up to Kuhn symmetry) at kh = 0.5, 0.75, 1, 1.25. `stiffness_family.py opt --rate-ks` minimizes it over a rule's C8 solution family.

**Why A91 holds the rate at 9** (`results/stiffness/rate/ML5n129q_rules.json`). C is the constant over the band, kh 0.5–1.25; C(0.25) is the constant at kh = 0.25.

| Stiffness | Score | C | C(0.25) | Bloch λ_max | Local rate, kh 0.5–1.25 |
|---|---:|---:|---:|---:|---|
| exact | 6.06 | 2.9e-11 | 1.35e-11 | 54,418 | 10.2–10.9 |
| A91 | 8.20 | 9.9e-11 | 1.24e-10 | 37,286 | 8.7–9.2 |
| CH98 | 6.24 | | 3.35e-11 | 55,827 | |
| JS110 | 6.80 | | 4.43e-11 | 51,372 | |

- A91's asymptotic constant is 9× that of exact stiffness. At kh ≥ 2 its errors change sign, so the kh = 2–3 scores of F17–F21 rated it well.
- Its error constant only reaches its asymptotic value as kh → 0. Over the band the meshes sample, it therefore converges at a local rate of about 9.
- No other atlas rule of degree 11 beats exact stiffness on this score. CH98 has a low constant but a large λ_max.

**Family optimization** (`results/rate_F23.sh` stage B; compass search, 60 iterations, sigma 0.003). `--add ORBITS` adds new symmetric orbits of small weight to a rule and corrects back onto the C8 variety. That widens a family whose own dimension is small.

| Start | Points | Final score |
|---|---:|---:|
| CH98 | 98 | 6.18 |
| JS110 | 110 | 6.65 |
| CH98 + I12 | 110 | 6.05 |
| CH98 + I24 (seed 1) | 122 | 4.57 |
| CH98 + I24 (seed 2, restarted) | 122 | 4.43 |
| CH98 + I24 + I12 | 134 | 5.43 |
| JS110 + I24 | 134 | 5.03 |
| CH98 + 2 I24 | 146 | **4.37** |
| CH98 + 3 I24 | 170 | 4.83 |

One added 24-point orbit is what matters. A second one gains 1%, and the larger families do not converge in 60 iterations.

**q122** (`results/stiffness/ML5n129q-stiffness-q122.json`; CH98 + I24, orbit counts (0,5,1,4,2), 5 free parameters).
- It passes C6–C8 on ML5n129q (`stiffness_verify.py`): exactness 5.8e-16, nullity 1, minimum weight × n 0.117, smallest barycentric coordinate 0.0089.
- Score 4.43: 27% below exact stiffness and 46% below A91.
- Bloch λ_max is 40,934.
- Its constant is 1.6e-11 to 2.0e-11 at every kh from 0.25 to 1.25, so its local rate is 9.6–9.95 and goes to 10.
- The 146-point rule q146 (`ML5n129q-stiffness-q146.json`) scores 1% better but sits close to the edge of the family: minimum weight × n 0.014, barycentric coordinate 7.9e-4. q122 is the rule to use.

**Mesh errors below the double floor** (`src/mesh_hp.py`). The plain-Lanczos errors of `cost_compare.py` carry an absolute noise of about ε·λ_max per eigenvalue. At N = 9–10 that is 2.5–3e-11 relative on the lowest mode, the size of the errors being measured.
- The first q122 run gave 7.1e-11 at N = 9 and 5.2e-11 at N = 10, an apparent rate collapse to 4.8 and then 2.8. At N = 10 the "worst" mode was mode 1, which is pure noise.
- `mesh_hp.py` keeps the Lanczos eigenvectors and computes K·X element by element in double-double. It then takes Rayleigh–Ritz values on that subspace, which are accurate to |residual|²/gap ≈ 1e-18.
- Refined against double results, (error, double):

| N | q122 | A91 | exact |
|---|---|---|---|
| 8 | 1.27e-10, 1.26e-10 | 1.61e-10, 1.69e-10 | 1.81e-10, 1.79e-10 |
| 9 | 3.27e-11, 3.45e-11 (7.1e-11 first run) | 5.58e-11, 5.87e-11 | 5.04e-11, 5.06e-11 |
| 10 | 9.98e-12, 5.41e-11 | | |

- F22's A91 and exact results at N ≤ 9 stand, within 5%. The worst mode there is a high one, where the noise is relatively small.
- Per-mode noise in the double values reaches 5e-11 relative at N = 10. Double precision cannot measure errors below about 1e-10 at degree 5 and N ≥ 9. F22's crossover estimate for exact stiffness rested on N = 9 data that were barely clear of this floor.

**Mesh rates** (`cost_ML5n129q_q122_N{5..10}.json` from double for N = 5–7; refined `stiffness/rate/meshhp_*` for N = 8–10). ML5n129q + q122, (error, cost):

| N | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| q122 | 2.64e-8, 1.26e10 | 3.39e-9, 2.62e10 | 5.86e-10, 4.85e10 | 1.27e-10, 8.29e10 | 3.27e-11, 1.33e11 | 9.98e-12, 2.02e11 |

- Rates between successive meshes: 11.3, 11.4, 11.4, 11.5, 11.3. The early rate does not fade as A91's did. The mesh rate exceeds the Bloch local rate here, as it does with exact stiffness (10.9).
- At equal N, q122 costs 1.05× A91 (λ_max 3.33e6 against 3.01e6 at N = 9) and 0.87× exact stiffness.

Cost at equal error (`results/cost_table_F23_crossover.json`; * = extrapolated; q122 is measured down to 1e-11):

| Error | ML4n88 + CH59 | ML5n129q + A91 | ML5n129q exact | ML5n129q + q122 | q122 / A91 | q122 / degree 4 |
|---|---:|---:|---:|---:|---:|---:|
| 1e-8 | 1.1e10 | **1.5e10** | 2.2e10 | 1.8e10 | 1.20 | 1.92 |
| 1e-9 | 2.9e10 | **3.4e10** | 5.1e10 | 4.0e10 | 1.17 | 1.39 |
| 2e-10 | 5.9e10* | 7.2e10 | 9.2e10 | **7.1e10** | 0.99 | 1.20 |
| 1e-10 | 8.1e10* | 9.8e10 | 1.2e11 | **9.0e10** | 0.92 | 1.12 |
| 5e-11 | 1.1e11* | 1.3e11* | 1.5e11* | **1.15e11** | 0.86 | 1.04 |
| 2e-11 | 1.7e11* | 2.0e11* | 2.1e11* | **1.58e11** | 0.79 | 0.95 |
| 1e-11 | 2.3e11* | 2.7e11* | 2.8e11* | **2.02e11** | 0.75 | 0.89 |
| 1e-12 | 6.3e11* | 7.5e11* | 6.5e11* | **4.6e11*** | 0.61 | 0.72 |
| 1e-13 | 1.8e12* | 2.1e12* | 1.5e12* | **1.0e12*** | 0.50 | 0.58 |

(Degree 4 is the cheaper of ML4n88 and ML4n88c + CH59. Bold marks the cheapest degree-5 option.)

**Consequence (revises F22).**
- With q122, degree 5 is cheaper than degree 4 below about 3e-11. The degree-5 side is measured there: q122 at N = 9–10.
- The degree-4 side is extrapolated from N = 12 at ML4n88 + CH59's last rate of 8.9. If that rate falls toward 8, as F22 found it doing, degree 4 costs more and the crossover moves up, toward 5e-11.
- F22's bound of 5e-12 to 1e-13 assumed degree 5 at rate 9–10.5. A rule with a flat error constant lifts the measured rate to 11.3–11.5, and the crossover rises by one to two decades.
- At degree 5, A91 remains the better rule above about 2e-10, where its pre-asymptotic rate of 12 helps. q122 is better below that: 8–25% cheaper down to 1e-11, and 0.7–0.8× exact stiffness at every error.

Lessons:
1. The kh = 2–3 Bloch scores of F17–F21 rank rules by a constant that does not govern the asymptotic rate. A rule can look good there because its error changes sign, and then converge at 9 instead of 10. Scoring over kh ≤ 1.25 with signed errors and the floor subtracted found a rule that is better at every kh.
2. Below about 1e-10 at degree 5, maximum-over-modes errors from double Lanczos are unreliable. The noise lands in low modes and can double the reported error. Refine with `mesh_hp.py` before reading rates there.

Code changes:
- `src/stiffness_family.py`: `--add`, `--add-weight`, `--add-seed` (`add_orbits`); `--rate-ks`, `--rate-band` (`RateScorer`); polish steps in `correct()`, because a corrector residual of ~1e-13 biased the small-kh δ; `lagrange_gradients_dd(split=True)`.
- `src/stiffness_nbscore.py`: `--rate-ks`, `--rate-band`.

Files:
- Code: `src/bloch_hp.py`, `src/mesh_hp.py`, `src/stiffness_family.py`, `src/stiffness_nbscore.py`.
- Scripts: `results/rate_F23.sh`, `results/mesh_F23.sh`, `results/mesh_hp_F23.sh`.
- Rules: `results/stiffness/ML5n129q-stiffness-q122.json`, `results/stiffness/ML5n129q-stiffness-q146.json`, `results/stiffness/verify_ML5n129q_F23.{json,log}`.
- Scores and family runs:
  - `results/stiffness/rate/ML5n129q_rules.{json,log}`, `ML5n129q_F23_final.json`, `fam_*.{json,log}`.
  - `ML5n129q_rules_smallk.json` was computed before the floor subtraction and is superseded.
- Meshes: `results/cost_ML5n129q_q122_N{5..10}.{json,log}`, `results/stiffness/rate/meshhp_{q122,A91,exact}_N*.{json,log}`, `results/cost_table_F23_crossover.json`.

## F24. Space optimization of ML5n156a by face moves: the cheapest degree-5 element from 1e-7 to 1e-10, level with degree 4 from 1e-9 to 1e-10 (verified spaces; numerical costs)

This follows up the F20 open item: redesign the space of ML5n156a (U(5,7,7,9), nodes and weights fixed) with the F9 tool.

**Tool fixes first.**
- `spaceopt.py` lifted only face generators (support 3). U(5,7,·,·) also has degree-6 and 7 edge generators (support 2), so Setup failed its dimension check (108 + 36 ≠ 156). Edge generators are now lifts too. With `--face-moves`, an edge lift's corrections may use face functions x_i x_j x_k m on the two faces through its edge. These vanish on every edge, so edge traces never change.
- Setup's parameter bases come from SVD null spaces, which LAPACK picks differently for different BLAS thread counts. A checkpoint's `params` therefore only reproduce at the run's thread count (a kmax 6 point logged at λ_max 5.2e4 rescored as 1.7e7 with 2 threads instead of 1). Checkpoints now also store the space rows. All runs here used 1 thread.

**Bubble-only redesign cannot work.**
- At kmax 5 (bubbles up to degree 9 = p3) the admissible bubbles of each irrep are exactly forced + needed: triv 3 + 3 = 6, two 1 + 3 = 4, std 4 + 6 = 10, stdsign 1 + 3 = 4. So exactness at these nodes pins the bubble space, and every random choice gives λ_max 237,984 to six digits.
- 75% of the top mode sits on the vertex (17.5%, w·n = 0.0085) and the first and third edge orbits (30%, 28%), with 16% on the third face orbit. Bubbles cannot change the traces there.
- **Lower bound** (`src/bubble_bound.py`): for a mesh vector that vanishes at interior nodes, the energy is at least that of the harmonic extension of its (fixed) trace. So λ_max ≥ the Bloch λ_max of the boundary Schur complement, for every bubble space. With the extension approximated by b·P_k this gives 85,160, 81,889 and 81,546 for k = 5, 6, 7, an estimated floor of about **8.15e4** for a bubble-only redesign. **Scope of this bound:** the harmonic extension is approximated in b·P_k, and the spaces b·P_k are nested, so the computed value can only decrease as k grows (ML5n156a: 85160, 81889, 81546 for k = 5, 6, 7). Each value is therefore a lower bound only for spaces with these boundary nodes, weights and traces whose bubbles lie in b·P_k. It approaches the bound for arbitrary bubbles from above, so it is a numerical estimate of that bound, not a proven floor.
- A bubble-only ES at kmax 6 reached 2.17e5 (random best; stopped).
- Check: for ML5n115 the same bound is 3.06e4, above F10's 8.74e3. F10 used `--face-moves` (its lift slots are 71-dimensional, more than the 56 bubbles), which changes the face trace, so the bound does not apply to it.

**Face moves** (`results/spaceopt_bloch_n156_k{5,6,7}_face.*`; ES, λ = 16, 800 generations, objective Bloch λ_max). The kmax 6 run has 228 + 126 parameters.

| kmax | Random best | Final λ_max |
|---:|---:|---:|
| 5 | 1.99e5 | 1.90e5 (stalled; stopped at 260) |
| 6 | 1.66e5 | **32,768** |
| 7 | 1.51e5 | 28,794 |

Degree-10 face functions are what make the difference.

**Dispersion score objective.** `spaceopt.py --objective score --kref 2,2.5` minimizes n·√λ_max·e^(2/p), with e guarded as in `p6_anneal.score` and computed in float. Float is enough at kh ≥ 2 (`spaceopt_score.py` agrees with the 40-digit stiffness to 2e-11; e noise is about 5e-11). Three runs: A, from the kmax 6 point at generation 200; B, from the kmax 6 end point; C, at kmax 7.

**Rate score in double-double** (`src/space_hp.py`, `results/space_hp_n156_round{1,2,3}.json`). This is the F23 tool for a spaceopt space: 40-digit Lagrange coefficients over the degree-D monomials, exact monomial stiffness, Rayleigh quotients in dd. It reproduces `bloch_hp.py`'s exact-stiffness deltas for the original space to ~1e-20 absolute. C(kh) = worst |δ|/kh¹⁰ over 14 directions; score = n·√λ_max·Cmax^(2/5) over kh 0.5–1.25, as in F23.

| Space | λ_max | C(0.5) | C(1.25) | C(2) | C(3) | Rate score |
|---|---:|---:|---:|---:|---:|---:|
| ML5n156a, original | 237,984 | 9.3e-12 | ~8e-12 | 5.9e-12 | 4.1e-12 | 10.6 |
| face, kmax 6, λ objective | **32,768** | **4.4e-12** | 1.0e-11 | 1.9e-11 | 3.5e-11 | **4.05** |
| face, kmax 7, λ objective | 28,794 | 4.1e-11 | 4.7e-11 | 5.4e-11 | 6.0e-11 | 6.99 |
| A (kmax 6, score objective) | 83,229 | 3.8e-12 | 3.3e-12 | 2.5e-12 | 4.0e-12 | 4.34 |
| B (kmax 6, score objective) | 59,199 | 6.9e-12 | 4.9e-12 | 3.2e-12 | 7.1e-12 | 4.66 |
| C (kmax 7, score objective) | 66,470 | 7.2e-12 | 4.6e-12 | 2.0e-12 | 4.1e-12 | 5.03 |
| *ML5n129q exact / A91 / q122 (F23)* | 54,418 / 37,286 / 40,934 | | | | | *6.06 / 8.20 / 4.43* |

- The λ objective at kmax 6 lowers λ_max 7.3× and also halves the small-kh constant. Its constant grows with kh (local rate 10.7–11.4), so it is the best space below kh ≈ 1 and a poor one at kh ≥ 2.
- The kh 2–2.5 score objective gives flat constants (A) or constants that grow toward small kh (B, C: local rate 7.9–9.7). C is F23's trap again: good at kh 2.5 by a sign change, worse below.

**Verified spaces** (`verify_space.py`, `results/verify_spaceopt_n156_*.log`):

| Space | P5 ⊂ U | Exactness on U·P3 | Nodal cond | Face trace | λ1 error N = 1, 2, 3 |
|---|---:|---:|---:|---|---|
| kmax 6, λ objective | 2.7e-13 | 1.9e-14 | 49 | 36 on 36 face nodes, rank 36 | 4.7e-5, 2.0e-7, 1.9e-9 (rates 7.9, 11.4) |
| A | 2.6e-13 | 2.5e-14 | 63 | 36 on 36, rank 36 | 1.4e-4, 1.5e-8 (rate 13.2) |

**Mesh test** (`cost_compare.py --space`, Lanczos, 11 Dirichlet modes, exact stiffness; points marked with a double value were refined by `mesh_hp.py --space`). (error, cost = cells·nodes²·√λ_max):

| N | ML5n156a original (F20) | kmax 6, λ objective | A | ML5n129q + q122 (F23) |
|---|---|---|---|---|
| 3 | 3.60e-7, 5.7e9 | 4.68e-6, 2.14e9 | 6.12e-7, 3.41e9 | |
| 4 | 2.16e-8, 1.80e10 | 1.85e-7, 6.78e9 | 1.13e-8, 1.08e10 | |
| 5 | 2.97e-9, 4.42e10 | 1.44e-8, 1.66e10 | 1.36e-9, 2.63e10 | 2.64e-8, 1.26e10 |
| 6 | | 1.76e-9, 3.44e10 | 2.51e-10 (double 2.69e-10), 5.46e10 | 3.39e-9, 2.62e10 |
| 7 | | 3.02e-10 (double 3.04e-10), 6.37e10 | **5.81e-11** (double 7.3e-11 and 1.08e-10 in two runs), 1.01e11 | 5.86e-10, 4.85e10 |
| 8 | | 6.58e-11 (double 6.85e-11), 1.09e11 | **1.61e-11** (double 8.29e-11), 1.73e11 | 1.27e-10, 8.29e10 |

- Rates between successive meshes: the λ-objective space gives 11.2, 11.4, 11.5, 11.5, 11.4; A gives 13.9, 9.5, 9.3, 9.5, 9.6.
- At N = 8 the double Lanczos error for A (8.3e-11) is 5× the refined one; the double floor ε·λ_max/λ₁ is 4.0e-11 there.
- With the λ objective, the error at N = 3–5 is 5–13× larger than the original's, because the 11 modes sit at kh ≈ 2–3.6 there. A keeps the original's error and cuts λ_max 2.9×.
- At N = 7 a double Lanczos error for A came out at 1.08e-10, about twice the refined value. As in F23, double cannot be trusted below about 1e-10 at degree 5.

**Cost at equal error** (`cost_table.py`, `results/cost_table_F24.json`; refined values used where shown above; * = extrapolated). Degree 4 is the cheaper of ML4n88 and ML4n88c + CH59. "ML5n129q best" is the cheaper of A91 and q122.

| Error | ML5n156a original | kmax 6, λ objective | **A** | ML5n129q best | Degree 4 | A / ML5n129q best | A / degree 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-6 | 4.3e9 | 3.7e9 | 3.0e9* | 3.0e9 | **1.5e9** | 0.98 | 1.98 |
| 1e-7 | 9.6e9 | 8.4e9 | 5.8e9 | 6.8e9 | **3.6e9** | 0.84 | 1.61 |
| 1e-8 | 2.6e10 | 1.9e10 | 1.14e10 | 1.49e10 | **9.3e9** | 0.76 | 1.22 |
| 1e-9 | 7.2e10* | 4.2e10 | 3.01e10 | 3.45e10 | **2.90e10** | 0.87 | 1.04 |
| 3e-10 | 1.2e11* | 6.4e10* | 5.06e10 | 5.97e10 | **4.92e10** | 0.85 | 1.03 |
| 1e-10 | 2.0e11* | 9.4e10 | **8.05e10** | 9.0e10 | 8.05e10* | 0.89 | 1.00 |
| 5e-11 | 2.8e11* | 1.2e11* | **1.08e11** | 1.15e11 | 1.10e11* | 0.94 | 0.98 |

**Consequence.**
- The F20 lead holds in part. Space optimization lowers ML5n156a's λ_max 3–7× without losing the error constant, which on the asymptotic band even improves. It gets there only by changing the face trace (face moves). Bubbles alone are capped at λ_max ≈ 8.15e4 by the trace energy of the vertex and edge nodes.
- Space A (score objective at kh 2–2.5) makes ML5n156a the cheapest degree-5 element from 1e-7 to 1e-10. It costs 0.76–0.89× ML5n129q with its best rule there, and 0.42–0.60× its own original space. This is with exact stiffness, while ML5n129q has the benefit of A91/q122.
- Degree 4 stays cheaper above about 1e-9 (1.2–2× at 1e-6 to 1e-8). From 1e-9 to 1e-10 the two are within ±4%, which is below this comparison's resolution of about 10%. F23 put the crossover near 3e-11; with ML5n156a-A it moves up to between about 1e-9 and 1e-10.
- A is not the asymptotic winner. Its mesh rate is about 9.5, against the λ-objective space's 11.5. In the band rate score (F23's measure for errors below ~1e-10) the λ-objective space scores 4.05 against A's 4.34. The two cost curves meet only beyond 5e-11 (extrapolated). As in F22, the right space depends on the error band.
- The objective decides the outcome. Pure λ_max buys a small asymptotic constant at a large constant at kh ≥ 2. The kh 2–2.5 score keeps the constant flat over the band the meshes sample.

Caveats:
- The spaces are floating-point rows (`space_rows_homog_D`, degree 10), as in F9/F10. ML5n156a's nodes and weights are themselves numerical (F20, not certified). Nothing here is proven.
- Costs use exact stiffness, which for a degree-10 space needs a degree-18 rule (the atlas stops at 16). A stiffness rule (F17, F23) would also change λ_max and the constant; that was not tried.
- `fem_test.reference_matrices` (float) has row sums of ~5e-7 for ML5n156a. That is harmless for λ_max (`cfl_rank.py`, `family_scan.py`) but swamps e(kh), so `spaceopt_score.py` uses the 40-digit stiffness for an element's own space.

**Positivity certificates for U(5,7,7,8) and U(5,7,8,9) (not attempted).** U(5,7,7,8) has 25 invariant equations in 27 unknowns (`p5_pm_scan.jsonl`), so its real solution set is 2-dimensional, cut out by polynomials of degree up to 12. None of the three global routes is feasible:
- A Lasserre/SOS bound on the maximum margin needs moment matrices of order 6 in 27 variables, with C(33, 6) ≈ 1.1e6 rows.
- A certified homotopy or Gröbner basis would have to enumerate every real component at a Bézout number far beyond reach.
- Interval branch-and-bound at the resolution that the −0.014 margin needs means about 100²⁷ boxes.

U(5,7,8,9) is larger (31 equations, gap 4). Both stay "not found", per the PLAN stop rule.

Files:
- Code: `src/spaceopt.py` (edge lifts, face moves for edge lifts, `--objective score`, `--kref`, space rows in checkpoints), `src/bubble_bound.py`, `src/spaceopt_score.py`, `src/space_hp.py`, `src/cost_compare.py --space`, `src/mesh_hp.py --space`.
- Runs: `results/spaceopt_bloch_n156_k{6,7}_face.{json,log}`, `results/spaceopt_bloch_n156_k5_face.log`, `results/spaceopt_bloch_n156_k{6,7}.log` (bubble-only, stopped), `results/spaceopt_score_n156_k{6,7}_face{,_b}.{json,log}`, `results/spaceopt_n156_original_D9.json`.
- Scores and bounds: `results/space_hp_n156_round{1,2,3}.json`, `results/bubble_bound_n{156,115}.{json,log}`, `results/verify_spaceopt_n156_{k6_face,scoreA}.log`.
- Meshes: `results/cost_ML5n156a_k6face_N{3..7}.*`, `results/cost_ML5n156a_k6scoreA_N{3..7}.*`, `results/meshhp_ML5n156a_scoreA_N{6,7,8}.*`, `results/meshhp_ML5n156a_k6face_N{7,8}.*`, `results/cost_table_F24.json`.

## F25. Face moves on ML4n88d and ML5n129q: the cheapest element at every error from 1e-4 to 2e-11; the degree-4/5 crossover moves up to about 5e-9 (verified spaces; numerical costs)

This follows up the F24 open item: the same face-move space optimization (F9 tool, `--face-moves`), applied to ML4n88d (U(4,5,6,7), the F22 element) and ML5n129q (U(5,6,7,8), the F23 element). Nodes and weights are kept fixed. Every run used 1 BLAS thread, ES with λ = 16.

**New tool.** `src/spaceopt_seed.py` gives the spaceopt parameters of an element's own space, for a warm start (`--init`). The lift corrections are 0, and each irrep slot gets the admissible bubble that lies in the own space. The own space comes from a bubble-only Setup at kmax = p3 − 4, where exactness pins the bubbles. The seed reproduces the own space exactly (λ_max 6,468.3 for ML4n88d and 54,418.5 for ML5n129q). It fails for ML5n129q at kmax 5 (the triv slot finds no admissible bubble of the own space, not investigated).

**Pass 1, λ_max objective** (`results/spaceopt_bloch_{n88d_k4,n88d_k5,n129q_k5,n129q_k6}_face.*`, 800 generations from the best of 40 random admissible spaces):

| Element | Own space (exact stiffness) | With its rule | kmax p3−3 | kmax p3−2 |
|---|---:|---:|---:|---:|
| ML4n88d | 6,468 | 3,415 (q59b) | 3,763 | **2,567** |
| ML5n129q | 54,418 | 40,934 (q122) | 29,775 | **21,946** |

As at ML5n156a, degree p3 + 2 face functions give the most. But at degree 4 this pure λ_max objective ruins the error. The small-kh constant C grows from 2.0e-9 to 2.0e-8 (kmax 4) and 1.3e-7 (kmax 5), and the rate score goes from 0.97 to 2.3 and 4.9. At ML5n129q kmax 6 the constant grows 7×, to 1.9e-10 (rate score 8.2 against 6.06).

**Pass 2, dispersion score objective** (`--objective score`; 600 generations; ML4n88d kref 1.5, 2.5, ML5n129q kref 2, 2.5). Each run starts either from the pass-1 end point or from the seed (own space, "s"). The values below are the objective n·√λ_max·e^(2/p) (float, lower is better):

| Run | Start | Objective at start | Final |
|---|---|---:|---:|
| ML4n88d kmax 4 | pass 1 | 90 | 30.5 |
| ML4n88d kmax 5 | pass 1 | 180 | **17.5** |
| ML4n88d kmax 4 s | own space | 75.9 | 33.4 |
| ML4n88d kmax 5 s | own space | 75.9 | 31.3 |
| ML5n129q kmax 6 | pass 1 | 317 | **111** |
| ML5n129q kmax 6 s | own space | 305 | 151 |
| ML5n129q kmax 5 | pass 1 | | 153 |

Starting from the λ_max optimum beats starting from the own space at both degrees. This is the route that gave F24's space A too.

**Rate score in double-double** (`space_hp.py`, `bloch_hp.py` for the own spaces and rules; `results/space_hp_n88d_round{1,2}.json`, `results/space_hp_n129q_round1.json`, `results/stiffness/rate/ML4n88d_rules.json`). C(kh) = worst |δ|/kh^(2p) over 14 directions; score = n·√λ_max·Cmax^(2/p) over kh 0.75–1.25.

| Space | λ_max | C(0.5) | C(1.25) | C(2) | C(3) | Rate score |
|---|---:|---:|---:|---:|---:|---:|
| ML4n88d, exact | 6,468 | 1.3e-9 | 2.0e-9 | 5.3e-9 | 1.0e-8 | 0.966 |
| ML4n88d + q59b | 3,415 | 2.9e-9 | 2.9e-9 | 2.5e-9 | 8.6e-9 | 0.854 |
| ML4n88d, kmax 4, λ objective | 3,763 | 2.0e-8 | 2.0e-8 | 2.1e-8 | 2.2e-8 | 2.32 |
| ML4n88d, kmax 5, λ objective | 2,567 | 1.3e-7 | 1.2e-7 | 1.0e-7 | 8.4e-8 | 4.86 |
| ML4n88d, kmax 4, score | 4,184 | 3.5e-9 | 2.4e-9 | 1.5e-9 | 3.9e-9 | 0.995 |
| **ML4n88d, kmax 5, score (ML4n88d-S)** | **2,871** | 2.4e-9 | 1.5e-9 | 1.4e-9 | 1.8e-9 | **0.667** |
| ML4n88d, kmax 4 s, score | 5,017 | 2.4e-9 | 2.3e-9 | 1.9e-9 | 4.6e-9 | 0.931 |
| ML4n88d, kmax 5 s, score | 3,316 | 4.4e-9 | 3.1e-9 | 2.1e-9 | 4.7e-9 | 0.977 |
| ML5n129q, exact | 54,418 | 1.6e-11 | 2.9e-11 | 4.5e-11 | 6.4e-11 | 6.06 |
| ML5n129q + q122 (F23) | 40,934 | | | | | 4.43 |
| ML5n129q, kmax 6, λ objective | 21,946 | 1.9e-10 | 1.9e-10 | 1.9e-10 | 1.7e-10 | 8.20 |
| **ML5n129q, kmax 6, score (ML5n129q-S)** | **23,326** | 2.4e-11 | 1.9e-11 | 1.5e-11 | 2.3e-11 | **3.61** |
| ML5n129q, kmax 6 s, score | 37,053 | 3.0e-11 | 2.3e-11 | 1.9e-11 | 2.7e-11 | 4.92 |
| ML5n129q, kmax 5, score | 34,956 | 2.9e-11 | 2.2e-11 | 1.7e-11 | 2.9e-11 | 4.73 |
| *ML5n156a, F24 best (λ objective / A)* | 32,768 / 83,229 | | | | | *4.05 / 4.34* |

- ML4n88d-S has 2.25× less λ_max than ML4n88d's own space and 1.19× less than with q59b, at a constant that is flat to within 2× over kh 0.5–3 and below q59b's everywhere. Its rate score is 22% below q59b's.
- ML5n129q-S has 2.33× less λ_max than its own space (1.75× less than with q122). Its constant rises gently toward small kh (local rate 9.5–9.9). Its rate score of 3.61 is the best at degree 5: 0.81× q122 and 0.89× the best ML5n156a space.

**Verified spaces** (`verify_space.py`, `results/verify_spaceopt_{n88d_k5scoreA,n129q_k6scoreA}.log`):

| Space | Degree | P_p ⊂ U | Exactness on U·P_{p−2} | Nodal cond | Face trace | λ1 error N = 1, 2 |
|---|---:|---:|---:|---:|---|---|
| ML4n88d-S | 9 | 8.8e-15 | 9.2e-16 | 24 | 25 on 25 face nodes, rank 25 | 3.1e-3, 1.4e-6 |
| ML5n129q-S | 10 | 5.3e-13 | 4.2e-15 | 47 | 33 on 33, rank 33 | 5.7e-4, 1.2e-7 |

**Mesh test** (`cost_compare.py --space --solver lanczos`, 11 Dirichlet modes, exact stiffness of the optimized space; ML5n129q-S at N ≥ 6 by `mesh_hp.py --space`, refined values, with double values in parentheses). (error, cost = cells·nodes²·√λ_max):

| N | ML4n88d-S | ML4n88d + q59b (F22) | ML5n129q-S | ML5n129q + q122 (F23) |
|---|---|---|---|---|
| 2 | 2.91e-3, 3.9e7 | 2.7e-3, 4.3e7 | | |
| 3 | 2.54e-5, 2.0e8 | 8.3e-5, 2.2e8 | 3.73e-6, 1.24e9 | |
| 4 | 1.17e-6, 6.4e8 | 5.3e-6, 6.9e8 | 1.06e-7, 3.91e9 | |
| 5 | 2.21e-7, 1.55e9 | 4.8e-7, 1.69e9 | 7.18e-9, 9.56e9 | 2.64e-8, 1.26e10 |
| 6 | 5.48e-8, 3.22e9 | 7.7e-8, 3.51e9 | 1.29e-9 (1.29e-9), 1.98e10 | 3.39e-9, 2.62e10 |
| 7 | 1.66e-8, 5.97e9 | 2.4e-8, 6.51e9 | 2.93e-10 (2.94e-10), 3.68e10 | 5.86e-10, 4.85e10 |
| 8 | 6.27e-9, 1.02e10 | 8.4e-9, 1.11e10 | 8.04e-11 (8.18e-11), 6.27e10 | 1.27e-10, 8.29e10 |
| 9 | 2.80e-9, 1.63e10 | 3.3e-9, 1.78e10 | 2.55e-11 (2.66e-11), 1.00e11 | |
| 10 | 1.32e-9, 2.49e10 | 1.44e-9, 2.71e10 | | |
| 12 | 3.44e-10, 5.16e10 | | | |

- Mesh rates: ML4n88d-S 7.5, 7.7, 7.8, 7.3, 6.9, 7.1, 7.4 from N = 4 on, below the nominal 8 because its constant grows toward small kh. ML5n129q-S 12.4, 12.1, 9.4, 9.6, 9.7, 9.8.
- Each optimized space has lower error than the element with its best rule at every N from 3 on, at 8–24% lower cost per mesh.

**Cost at equal error** (`cost_table.py`, `results/cost_table_F25.json`; * = extrapolated). Ratios use unrounded costs. "Previous best" is the cheapest element of F22–F24 at that error: ML4n94 at 1e-4 and 1e-5, ML4n88d + q59b at 1e-6 and 1e-7, ML4n88c + CH59 at 1e-8 and 3e-9, ML4n88 + CH59 at 1e-9 and 3e-10, ML5n156a-A (level with ML5n129q + q122 at 5e-11 and 2e-11) at 1e-10 to 2e-11.

| Error | ML4n88d-S | ML5n129q-S | ML4n88d + q59b | ML5n129q + q122 | ML5n156a-A (F24) | Previous best | New best / previous |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | **1.3e8** | 4.3e8* | 2.0e8 | 6.7e8* | 7.8e8* | 1.7e8 | 0.72 |
| 1e-5 | **2.8e8** | 9.0e8* | 5.3e8 | 1.5e9* | 1.5e9* | 3.8e8 | 0.75 |
| 1e-6 | **6.9e8** | 1.9e9 | 1.3e9 | 3.5e9* | 3.0e9* | 1.3e9 | 0.54 |
| 1e-7 | **2.4e9** | 4.0e9 | 3.2e9 | 7.8e9* | 5.8e9 | 3.2e9 | 0.74 |
| 1e-8 | **7.9e9** | 8.6e9 | 1.0e10 | 1.8e10 | 1.1e10 | 9.3e9 | 0.85 |
| 3e-9 | 1.6e10 | **1.4e10** | 1.9e10 | 2.7e10 | 1.9e10 | 1.7e10 | 0.80 |
| 1e-9 | 2.9e10 | **2.2e10** | 3.3e10* | 4.0e10 | 3.0e10 | 2.9e10 | 0.76 |
| 3e-10 | 5.6e10* | **3.6e10** | 6.0e10* | 6.1e10 | 5.1e10 | 4.9e10 | 0.74 |
| 1e-10 | 1.0e11* | **5.7e10** | 1.0e11* | 9.0e10 | 8.0e10 | 8.0e10 | 0.71 |
| 5e-11 | 1.5e11* | **7.6e10** | 1.5e11* | 1.1e11 | 1.1e11 | 1.1e11 | 0.71 |
| 2e-11 | 2.4e11* | **1.1e11*** | 2.4e11* | 1.6e11 | 1.6e11 | 1.6e11 | 0.70 |

**Consequence.**
- At the tabulated errors from 1e-4 through 1e-8, ML4n88d-S costs 0.54–0.85× the previous best. It also beats ML4n94 in ML4n94’s own pre-asymptotic band. From 3e-9 through 2e-11 the lowest tabulated cost is ML5n129q-S at 0.70–0.80× the previous best.
- The degree-4/5 crossover moves from between 1e-9 and 1e-10 (F24) up to about 5e-9 (1e-8: degree 4 cheaper by 8%; 3e-9: degree 5 cheaper by 12%).
- The gain at degree 4 is largest at 1e-6 (1.9×), where the 11 modes sit at kh ≈ 2–3 and ML4n88d-S's flat constant matters most. Its mesh rate of about 7.4 makes it lose to ML4n88 + CH59 below about 1e-9, but ML5n129q-S is cheaper there anyway.
- At both degrees the pure λ_max objective is a trap: λ_max falls 2.5× but the constant grows 7–60×. The useful spaces come from the score objective started at the λ_max optimum.
- With exact stiffness the optimized spaces are dearer per matvec than a rule would be in a matrix-free implementation; in the stored-matrix cost model used here they cost the same (n² per cell).

Caveats:
- The spaces are floating-point rows over degree 9 (ML4n88d-S) and 10 (ML5n129q-S) homogeneous monomials. ML4n88d's and ML5n129q's nodes and weights are proven (F22, F23 certificates), but the spaces are not certified, so the new elements are verified numerically only.
- Exact stiffness of a degree-9/10 space needs a degree-16/18 rule. No stiffness rule was searched for them; F17–F23 suggest a rule could lower λ_max further.
- ML4n88d-S at 3e-10 and below and ML5n129q-S at 1e-4, 1e-5 and 2e-11 are extrapolated.

Files:
- Code: `src/spaceopt_seed.py`.
- Runs: `results/spaceopt_bloch_{n88d_k4,n88d_k5,n129q_k5,n129q_k6}_face.{json,log}`, `results/spaceopt_score_{n88d_k4,n88d_k5,n129q_k5,n129q_k6}_face.{json,log}`, `results/spaceopt_score_{n88d_k4,n88d_k5,n129q_k6}_face_s.{json,log}`, `results/spaceopt_seed_{n88d_k4,n88d_k5,n129q_k6}_face.json`. ML4n88d-S is `results/spaceopt_score_n88d_k5_face.json`, ML5n129q-S is `results/spaceopt_score_n129q_k6_face.json`.
- Scores: `results/space_hp_n88d_round{1,2}.{json,log}`, `results/space_hp_n129q_round1.json`, `results/stiffness/rate/ML4n88d_rules.{json,log}`, `results/verify_spaceopt_{n88d_k5scoreA,n129q_k6scoreA}.log`.
- Meshes: `results/cost_ML4n88d_k5scoreA{,_odd,_N12}.{json,log}`, `results/cost_ML5n129q_k6scoreA_N345.{json,log}`, `results/meshhp_ML5n129q_k6scoreA_N{6,7,8,9}.{json,log}`, `results/cost_table_F25.json`.

## F26. Stiffness rules for the F25 spaces. ML4n88d-SR (ML4n88d-S re-optimized with A91 in the loop) costs 0.62–0.78× as much as ML4n88d-S at the tabulated errors from 1e-4 to 1e-9. At degree 5 q209 saves about 5% at fine tolerances (verified rules, numerical costs)

This follows up the F25 open item: stiffness rules for ML4n88d-S and ML5n129q-S, which F25 tested with exact stiffness only.

**Tools.**
- `src/stiffness_space.py` wraps a spaceopt space for the rule tools. Its basis is the degree-D monomials, with 40-digit Lagrange coefficients C' = Uᵀ V⁻¹ over them (`space_hp.lagrange_monomial_coeffs`). It builds the C8 system numerically (symmetrized DU × P_{p−1} vectors, SVD rank), checks C7 on the space's rows, and `verify` checks C6–C8 of a rule for a space.
- `stiffness_family.py`, `stiffness_search.py`, `bloch_hp.py`, `cost_compare.py` and `mesh_hp.py` take `--space`, also together with `--rule`. `lagrange_gradients_dd` now returns as many columns as C has.
- `spaceopt.py --rule` evaluates every candidate space with that rule's stiffness instead of exact integration, and rejects a candidate that fails C7 at the rule's points. The rule must satisfy C8 for every candidate, which holds for a full-degree rule of high enough degree.
- Check: `bloch_hp.py --space S --rules exact` reproduces `space_hp.py` for ML4n88d-S (λ_max 2870.85, rate score 0.66749), and `spaceopt.py --rule` reproduces `bloch_hp`'s λ_max for exact, the degree-16 rule, A91 and JS110 (2870.85, 2870.85, 2536.61, 3589.36).

**C8 is full-degree for both spaces.** The C8 system has full rank: 27 equations = full degree 11 for ML4n88d-S (degree-9 space, p = 4), 39 = full degree 13 for ML5n129q-S (degree 10, p = 5). So every degree-11 (13) rule qualifies, and nothing smaller than a full-degree rule exists in the C8 sense. The degree-11 atlas rules and F23's q122 and q146 all qualify for ML4n88d-S. For ML5n129q-S only the degree-15/16 atlas rules (203–304 points) do.

**Rules on the fixed spaces** (`results/stiffness/rate/ML4n88dS_{atlas,q122}.json`, `ML5n129qS_atlas.json`; rate score as in F25, kh band 0.75–1.25):

| Space | Rule | λ_max | C(0.75) | C(2) | Rate score |
|---|---|---:|---:|---:|---:|
| ML4n88d-S | exact | 2,871 | 2.1e-9 | 1.4e-9 | **0.667** |
| ML4n88d-S | A91 / CH98 / JS110 | 2,537 / 3,032 / 3,589 | 1.8e-8 / 8.1e-9 / 6.2e-9 | | 1.80 / 1.33 / 1.27 |
| ML4n88d-S | q122 / q146 | 2,543 / 2,409 | 1.3e-8 / 1.2e-8 | | 1.57 / 1.47 |
| ML5n129q-S | exact | 23,326 | 2.3e-11 | 1.5e-11 | 3.61 |
| ML5n129q-S | degree-15/16 atlas (6 rules) | 23,267–23,323 | 2.3–2.5e-11 | | 3.61–3.71 |

The F25 spaces were tuned for exact stiffness, and an under-integrating rule multiplies the degree-4 constant by 3–8×.

**Rule families on the fixed spaces** (`results/rate_F26.sh`, `stiffness_family.py opt --space`, 60 compass iterations, objective: worst constant over kh 0.75–2.5 at degree 4 and 0.75–2 at degree 5):
- Degree 4: CH98 1.327, CH98 + I24 1.327, CH98 + 2 I24 1.247, JS110 0.754. None reaches exact stiffness (0.667 on this objective).
- Degree 5: CH209 (slack 15) goes from 3.71 to 3.22 (λ_max 24,201, C(0.75) 1.65e-11), but the minimum weight × n falls to 0.0025 and a barycentric coordinate to 1e-5 on the way. Compass step 8 of 25 keeps margins of 0.029 and 5.6e-3 at a score of 3.39. That is **q209** (`results/stiffness/ML5n129qS-stiffness-q209.json`).
- A91 and MPC203 could not be decomposed into orbits by `stiffness_tables.orbit_decomposition` (not investigated).

**Space optimization with the rule in the loop** (`spaceopt.py --rule`, score objective, 600 generations):

| Run | Start | Objective at start | Final |
|---|---|---:|---:|
| ML4n88d, kmax 5, A91 | ML4n88d-S | 66.6 | **5.82** |
| ML4n88d, kmax 5, A91 | λ_max optimum (F25 pass 1) | 169 | 11.1 |
| ML4n88d, kmax 5, JS110 | ML4n88d-S | 41.9 | 15.9 |
| ML4n88d, kmax 5, A91, continued | the 5.82 point | 5.82 | 5.18 |
| ML5n129q, kmax 6, CH209 | ML5n129q-S | 115 | 101.2 |
| ML5n129q, kmax 6, CH209 family end point | ML5n129q-S | 145 | 106.3 |

For comparison, ML4n88d-S with exact stiffness scores 17.5 on this objective (kref 1.5, 2.5). (Corrected: the last three rows first gave scores logged before the runs ended, 5.28, 107.5 and 115. The rate scores below were always those of the final spaces.)

Double-double rate scores (`results/stiffness/rate/ML4n88dR_*.json`, `ML5n129qR_*.json`):

| Space + rule | λ_max | C(0.5) | C(1.25) | C(2) | C(3) | Local rate | Rate score |
|---|---:|---:|---:|---:|---:|---|---:|
| ML4n88d-S + exact (F25) | 2,871 | 2.4e-9 | 1.5e-9 | 1.4e-9 | 1.8e-9 | 7.2–7.8 | 0.667 |
| **ML4n88d-SR** (A91 loop from ML4n88d-S) + A91 | **2,599** | 7.9e-10 | 7.9e-10 | 8.0e-10 | 8.3e-10 | **8.00–8.12** | **0.385** |
| A91 loop, continued + A91 | 2,552 | 7.5e-10 | 7.5e-10 | 7.6e-10 | 8.0e-10 | 8.00–8.16 | 0.372 |
| A91 loop from the λ_max optimum + A91 | 2,802 | 9.3e-10 | 9.1e-10 | 8.8e-10 | 8.3e-10 | 7.85–7.99 | 0.433 |
| JS110 loop + JS110 | 3,862 | 1.4e-9 | 8.7e-10 | 8.0e-10 | 1.1e-9 | 7.0–10.2 | 0.599 |
| ML5n129q-S + exact (F25) | 23,326 | 2.4e-11 | 1.9e-11 | 1.5e-11 | 2.3e-11 | 9.3–9.9 | 3.61 |
| ML5n129q-S + q209 | 23,812 | 2.0e-11 | 1.6e-11 | 1.2e-11 | 2.9e-11 | 9.4–12.4 | 3.39 |
| ML5n129q-S + CH209 family end point | 24,201 | 1.8e-11 | 1.4e-11 | 1.3e-11 | 3.4e-11 | | 3.22 |
| CH209 loop + CH209 | 22,976 | 2.3e-11 | 1.7e-11 | 1.2e-11 | 2.1e-11 | | 3.47 |
| CH209 family-rule loop + that rule | 24,452 | 2.6e-11 | 1.8e-11 | 1.2e-11 | 2.1e-11 | | 3.69 |

- With A91 in the loop the degree-4 constant becomes flat to within 5% over kh 0.5–3 at 7.9e-10: 2.7× below ML4n88d-S's and 3.7× below ML4n88d + q59b's (F25). Its local rate is the nominal 8.00 down to kh 0.5. The rate score of 0.385 is 0.58× ML4n88d-S and 0.45× ML4n88d + q59b.
- The continued run is 3% better, below the resolution of the mesh comparison; ML4n88d-SR is the 5.82 point, which was mesh-tested.
- At degree 5 the loop does not help. Its float objective at kh 2–2.5 does not see the small-kh band (the dd scores above are worse than the fixed-space q209). The best degree-5 rule result is ML5n129q-S + q209.

**Verification** (`results/stiffness/verify_F26.jsonl`, `stiffness_space.py verify`; `results/verify_spaceopt_n88d_a91S.log`):

| Pair | Points | C6 min weight × n | C6 min barycentric | C8 (full degree) max residual | C7 |
|---|---:|---:|---:|---:|---|
| ML4n88d-SR + A91 | 91 | 0.150 | 1.0e-2 | 1.6e-15 (degree 11) | spurious-free (σ_{n−1}/σ₁ 1.2e-4, σ_n/σ₁ 1.1e-14) |
| ML5n129q-S + q209 | 209 | 0.029 | 5.6e-3 | 1.7e-15 (degree 13) | spurious-free (3.3e-5, 2.2e-15) |
| ML5n129q-S + CH209 family end point | 209 | 0.0025 | 1.1e-5 | 2.2e-15 | spurious-free (not used: too close to the family's edge) |

The ML4n88d-SR space passes `verify_space.py`: P4 ⊂ U, exactness on U·P2 8.1e-16, nodal condition 24, face trace 25 on 25.

**Mesh test** (`cost_compare.py --space --rule`, Lanczos, 11 modes; ML5n129q-S + q209 at N ≥ 6 by `mesh_hp.py --space --rule`, refined, double in parentheses). (error, cost):

| N | ML4n88d-SR + A91 | ML4n88d-S (F25) | ML5n129q-S + q209 | ML5n129q-S (F25) |
|---|---|---|---|---|
| 2 | 2.66e-3, 3.73e7 | 2.91e-3, 3.93e7 | | |
| 3 | 1.02e-5, 1.91e8 | 2.54e-5, 2.01e8 | 4.28e-6, 1.25e9 | 3.73e-6, 1.24e9 |
| 4 | 4.41e-7, 6.05e8 | 1.17e-6, 6.36e8 | 1.42e-7, 3.95e9 | 1.06e-7, 3.91e9 |
| 5 | 9.75e-8, 1.48e9 | 2.21e-7, 1.55e9 | 8.10e-9, 9.65e9 | 7.18e-9, 9.56e9 |
| 6 | 3.03e-8, 3.07e9 | 5.48e-8, 3.22e9 | 1.09e-9 (1.09e-9), 2.00e10 | 1.29e-9, 1.98e10 |
| 7 | 1.06e-8, 5.68e9 | 1.66e-8, 5.97e9 | 2.52e-10 (2.55e-10), 3.71e10 | 2.93e-10, 3.68e10 |
| 8 | 4.14e-9, 9.70e9 | 6.27e-9, 1.02e10 | 6.96e-11 (7.06e-11), 6.33e10 | 8.04e-11, 6.27e10 |
| 9 | 1.76e-9, 1.55e10 | 2.80e-9, 1.63e10 | | 2.55e-11, 1.00e11 |
| 10 | 8.10e-10, 2.37e10 | 1.32e-9, 2.49e10 | | |
| 12 | 2.07e-10, 4.91e10 | 3.44e-10, 5.16e10 | | |

- ML4n88d-SR has 0.38–0.66× ML4n88d-S's error at every N from 3 on, at 0.95× the cost. Its mesh rate rises from 6.4–6.8 (N = 4–7) to 7.3, 7.4 and 7.5 (N = 8–12), toward the Bloch rate of 8.0. The worst of the 11 modes is still pre-asymptotic there.
- q209 on ML5n129q-S raises the error 1.13–1.34× at N = 3–5, where the modes sit at kh ≈ 2–3.6 and q209's constant is larger than exact stiffness's. It lowers the error to 0.85–0.87× at N = 6–8, at 1.01× the cost.

**Cost at equal error** (`cost_table.py`, `results/cost_table_F26.json`; * = extrapolated): Ratios use unrounded costs. S denotes ML4n88d-S. The best other is the cheapest of the other columns, including q209.

| Error | **ML4n88d-SR + A91** | ML4n88d-S | ML5n129q-S | ML5n129q-S + q209 | ML4n88d + q59b | SR / S | SR / best other |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | **9.8e7** | 1.3e8 | 4.3e8* | 4.3e8* | 2.0e8 | 0.78 | 0.78 |
| 1e-5 | **1.9e8** | 2.8e8 | 9.0e8* | 9.4e8* | 5.3e8 | 0.67 | 0.67 |
| 1e-6 | **4.5e8** | 6.9e8 | 1.9e9 | 2.0e9 | 1.3e9 | 0.65 | 0.65 |
| 1e-7 | **1.5e9** | 2.4e9 | 4.0e9 | 4.4e9 | 3.2e9 | 0.62 | 0.62 |
| 1e-8 | **5.9e9** | 7.9e9 | 8.6e9 | 9.0e9 | 1.0e10 | 0.75 | 0.75 |
| 3e-9 | **1.2e10** | 1.6e10 | 1.4e10 | 1.4e10 | 1.9e10 | 0.74 | 0.84 |
| 1e-9 | 2.11e10 | 2.9e10 | 2.2e10 | **2.08e10** | 3.3e10* | 0.73 | 1.02 |
| 3e-10 | 4.0e10 | 5.6e10* | 3.6e10 | **3.4e10** | 6.0e10* |  | 1.17 |
| 1e-10 | 7.2e10* | 1.0e11* | 5.7e10 | **5.4e10** | 1.0e11* |  | 1.33 |
| 5e-11 | 1.0e11* | 1.5e11* | 7.6e10 | **7.3e10*** | 1.5e11* |  | 1.44 |

**Consequence.**
- ML4n88d-SR + A91 is cheapest at the tabulated errors from 1e-4 through 3e-9, at 0.62–0.84× the cost of the cheapest alternative. At the tabulated errors from 1e-4 through 1e-9 it costs 0.62–0.78× ML4n88d-S (F25) and 0.35–0.65× ML4n88d + q59b (F22). The last q59b cost is extrapolated.
- The degree-4/5 crossover moves back down from about 5e-9 (F25) to about 1e-9. At 1e-9 ML5n129q-S + q209 costs 1.7% less than ML4n88d-SR + A91, within the resolution of the comparison. At 3e-10 it costs 14% less.
- A rule only pays when the space is optimized with the rule in the loop. On the fixed F25 spaces no degree-4 rule beat exact stiffness, and at degree 5 the best rule with safe margins (q209) gains about 5% below 1e-9 and loses at 1e-8 and above. ML5n129q-S + exact stiffness or + q209 are the same within this comparison's resolution.
- ML4n88d-SR's Bloch constant is flat at the nominal rate 8. The mesh rate of 7.3–7.5 at N = 8–12 is therefore pre-asymptotic, unlike ML4n88d-S's (whose Bloch constant grows toward small kh).

Caveats:
- As in F25, the spaces are floating-point rows (degree 9 and 10) and not certified. The rules are verified in double (C6–C8), not certified.
- Below 3e-10, ML4n88d-SR is extrapolated from N = 12 (mesh rate 7.5).
- Rule-in-loop optimization at degree 5 used a float objective at kh 2–2.5. The band-matched rate objective (`space_hp.py` speed, about 5 s per evaluation) was not tried inside spaceopt.

Files:
- Code: `src/stiffness_space.py`; `--space` in `src/stiffness_family.py`, `src/stiffness_search.py`, `src/bloch_hp.py`; `--space` with `--rule` in `src/cost_compare.py`, `src/mesh_hp.py`; `--rule` in `src/spaceopt.py`.
- Rules: `results/stiffness/ML5n129qS-stiffness-q209.json` (A91 is `results/stiffness/atlas/CA-T3-11-91-PI-MPC.json`); families `results/rate_F26.sh`, `results/stiffness/rate/fam{4S,5S}_*.{json,log}`; verification `results/stiffness/verify_F26.jsonl`.
- Spaces: ML4n88d-SR is `results/spaceopt_rule_n88d_k5_a91_S.json` (to be used with A91); also `results/spaceopt_rule_n88d_k5_{a91_S2,a91_L,js110_S}.*`, `results/spaceopt_rule_n129q_k6_{ch209,ch209f}.*`; `results/verify_spaceopt_n88d_a91S.log`.
- Scores: `results/stiffness/rate/{ML4n88dS_atlas,ML4n88dS_q122,ML5n129qS_atlas,ML5n129qS_q209,ML5n129qS_ch209f,ML4n88dR_*,ML5n129qR_*}.json`.
- Meshes: `results/cost_ML4n88d_A91S_N{246810,3579,12}.*`, `results/cost_ML5n129qS_q209_N345.*`, `results/meshhp_ML5n129qS_q209_N{6,7,8}.*`, `results/cost_table_F26.json`.

## F27. Homotopy search for degree-15/16 stiffness rules: double-precision path tracking does not reach further than LM (numerical, negative)

This follows up the F21 open item: F21 suggested a globally convergent solver, such as a homotopy over one configuration's polynomial system, to search for symmetric rules smaller than CH209/q208/q244.

**Tool** (`src/stiffness_homotopy.py`). This is a parameter homotopy on the right-hand side for a square configuration (params = equations). Draw a start z0, set b0 = F(z0), and track F(z) = b along b0 → (b0 + b*)/2 + iγ|b* − b0|v → b* in complex arithmetic: batched RK4 predictor, three Newton corrections, adaptive step. Real endpoints are polished by LM and checked as in `stiffness_search.py` (C6 and C7). Starts are either random (`generic_params`) or a seed rule with every orbit parameter perturbed by N(0, σ²) (`--seed-rule`). The C8 equations are first rewritten in an L2(simplex)-orthonormal basis of their own span, using an exact rational LDLᵀ of the Gram matrix (`orthonormal_transform`). This lowers the Jacobian condition at CH209 from 1.4e7 to 5.9e4.

**Why it cannot search from random starts: conditioning.** The C8 Jacobian at a random start is nearly rank-deficient:

| System | Configuration | cond J at 6 random starts, monomial basis | orthonormal basis |
|---|---|---|---|
| ML4n72 (degree 9, 17 eq.) | (0,3,1,3,0) | 3e7–7e10 | 1e7–8e9 |
| ML6n298 (degree 15, 54 eq.) | (1,4,2,11,2), CH209's | 2e13–2e19 | 3e11–2e17 |

Near CH209 (orthonormal basis; 5 draws per σ): 3e4–2e6 at σ = 0.003, 3e5–2e7 at σ = 0.01, 1e8–9e10 at σ = 0.03, 2e11–3e22 at σ = 0.1. Good rules are islands of good conditioning, and between them the moment map is numerically singular (the Vandermonde-like decay of an ill-spread point set). This, not a small basin as such, is why F21's starts failed. In double precision, all 48 random-start paths at degree 15 stalled on the first segment.

**Runs** (`results/stiffness/hom/`; paths, reached the target, real, valid rules):

| Element / configuration | Start | γ | Paths | Reached | Real | Valid | Rule found |
|---|---|---:|---:|---:|---:|---:|---|
| ML4n72 (0,3,1,3,0) | random | 0.05 | 400 | 287 | 30 | 0 | – |
| ML4n72 (0,3,1,3,0) | random | 0.3 | 400 | 301 | 43 | 0 | – |
| ML4n72 (0,3,1,3,0) | q54, σ = 0.03 | 0.1 | 96 | 96 | 67 | 16 | q54 |
| ML4n72 (0,3,1,3,0) | q54, σ = 0.1 | 0.1 | 96 | 91 | 14 | 2 | q54 |
| ML6n298 (1,4,2,11,2) | random | 0.1 | 48 | 0 | 0 | 0 | – |
| ML6n298 (1,4,2,11,2) | CH209, σ = 0.01 | 0.002 / 0.01 / 0.1 | 3 × 48 | 35 / 45 / 46 | 9 / 15 / 11 | 5 / 9 / 5 | CH209 |
| ML6n298 (1,4,2,11,2) | CH209, σ = 0.03 | 0.002 / 0.01 / 0.1 | 3 × 48 | 23 / 22 / 28 | 0 | 0 | – |
| ML6n298 (1,4,2,11,2) | CH209, σ = 0.05 | 0.1 | 48 | 15 | 0 | 0 | – |

- At degree 9 the tracker works from random starts (72–75% of paths reach b*), but endpoints spread over many complex solutions. About 10% are real, and those mostly have a negative weight. In 800 paths none was q54. Plain random LM found q54 in F17, and F21's seeded LM refinds it within 400 starts. Each rule appears 576 times among the solutions (orbit order and parametrization symmetries), so the solution count is large even at 17 unknowns.
- Seeded at degree 15, the homotopy returns to CH209 from σ = 0.01 in 10–20% of paths. LM in the monomial basis does so in 5 of 10 trials (`src/stiffness_basin.py`, `lm_basis_CH209.log`; σ here is on the orbit parameters). From σ = 0.03, every converged path ends at a complex solution, for γ from 0.002 to 0.1, and LM fails too. So path tracking does not widen the reach around a rule.
- The other real endpoints in CH209's configuration (σ = 0.01) all have a negative weight.
- LM in the orthonormal basis does worse than in the monomial basis (0 of 10 against 5 of 10 at σ = 0.01): the transform helps the tracker's linear solves, not the least-squares landscape.

**Consequence.** Double-precision homotopy is not the globally convergent search F21 asked for:
- From random starts the Jacobian condition (1e11–1e19) is past double precision before the path starts.
- Near a rule, it reaches no further than LM.
- The total-degree or polyhedral start systems of a certified solve would have astronomically many paths (each of the 54 equations has degree up to 16 in the unknowns).
- Even at degree 9, path endpoints are dominated by complex and negative-weight solutions.

A search for smaller degree-15/16 rules would need multiprecision tracking (at least quad-double from random starts), or a structured start system, such as a configuration whose solutions are known in closed form. Neither is available here. The F21 conclusion stands: no rule smaller than CH209/q208/q244 is known, and none is excluded.

Lessons:
1. Before choosing a solver for a moment system, measure its Jacobian condition at the starts it will use. Here it explains both the narrow LM basins and the homotopy's failure.
2. An orthonormal basis of the equations conditions the linear algebra at good point sets (1.4e7 → 5.9e4 at CH209), but it does not change the geometry, and it makes LM worse.

Files:
- Code: `src/stiffness_homotopy.py` (tracker, `orthonormal_transform`, `--seed-rule`), `src/stiffness_basin.py` (LM in both bases), `src/stiffness_condition.py`, `src/stiffness_condition_random.py`.
- Results: `results/stiffness/hom/hom_{random_ML4n72,random_ML6n298,seed_ML4n72_q54,seed_ML6n298_CH209,seed_ML6n298_CH209_g}.json`, `cond_{CH209,random_298,random_72}.log`, `lm_basis_CH209.log`.

## F28. Refined degree-4 meshes to N = 16. ML4n88d-SR + A91 reaches 2.3e-11, F26’s extrapolation holds and the degree-5 advantage widens (numerical)

This follows up the F22/F23 open item: pin the degree-4/5 crossover with degree-4 meshes at N ≥ 14, read through `mesh_hp.py` (refined Rayleigh–Ritz in double-double), since double Lanczos is unreliable below about 1e-10. Since F26 the elements to compare are ML4n88d-SR + A91 (degree 4) and ML5n129q-S, with or without q209 (degree 5). The other parts of that item were done in F26: the rate objective at degree 4 gives ML4n88d-SR a constant flat to 5% at the nominal rate 8, using A91 instead of a new degree-9 rule.

**Runs** (`results/meshhp_F28.sh`, `results/meshhp_F28_N16.sh`, times in `results/meshhp_F28.times`; `mesh_hp.py --space --rule`, 11 Dirichlet modes):

| N | Unknowns | Refined error | Double Lanczos | ε·λ_max floor | Cost | Rate from previous N | Lanczos + refine (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 259,249 | 8.10e-10 | 8.10e-10 | 1.9e-12 | 2.37e10 | | 417 + 64 |
| 12 | 450,755 | 2.06e-10 | 2.06e-10 | 2.8e-12 | 4.91e10 | 7.52 | 754 + 155 |
| 14 | 718,941 | 6.34e-11 | 6.35e-11 | 3.8e-12 | 9.10e10 | 7.64 | 1125 + 323 |
| 16 | 1,076,719 | 2.26e-11 | 2.28e-11 | 5.0e-12 | 1.55e11 | 7.73 | 1575 + 710 |

- Refined and double agree to 1% down to N = 16. At these errors the floor is 4–5× below the error, so the double values of F26 at N ≤ 12 stand.
- The mesh rate keeps rising toward the Bloch rate of 8.0 (F26: 7.3–7.5 at N = 8–12).
- Memory: N = 16 passed 9.8 GB within 30 s of starting (8 threads) and then ran at about 6 GB. Running it beside N = 10–14 took free RAM to 0.4 GB, so it was stopped and rerun alone.

**Cost at equal error** (`cost_table.py`, `results/cost_table_F28.json`, degree 5 as in F26, * = extrapolated). Ratios use unrounded costs. Here the denominator is the cheapest non-extrapolated degree-5 cost when available. At 2e-11 all three costs are extrapolated and the denominator is q209.

| Error | ML4n88d-SR + A91 | ML5n129q-S + q209 | ML5n129q-S | Degree 4 / best degree 5 |
|---|---:|---:|---:|---:|
| 1e-9 | 2.11e10 | 2.08e10 | 2.2e10 | 1.02 |
| 3e-10 | 4.0e10 | **3.4e10** | 3.6e10 | 1.17 |
| 1e-10 | 7.2e10 | **5.4e10** | 5.7e10 | 1.32 |
| 5e-11 | 1.0e11 | 7.3e10* | **7.6e10** | 1.35 |
| 3e-11 | 1.3e11 | 9.0e10* | **9.4e10** | 1.43 |
| 2e-11 | 1.7e11* | 1.1e11* | 1.1e11* | 1.55* |

**Consequence.**
- The degree-4/5 crossover is at about 1e-9, now with degree 4 measured down to 2.3e-11. F26's extrapolation from N = 12 (7.2e10 at 1e-10, 1.0e11 at 5e-11) is confirmed to two digits.
- At the tabulated errors from 3e-10 through 3e-11 the degree-4 to degree-5 cost ratio rises from 1.17 to 1.43. With cost ∝ N⁴, degree 4 at rate 7.7–8 costs 3.2–3.3× more per decade of error, against 2.6× for ML5n129q-S at its measured rate of 9.75 (N = 8→9). Degree 4 does not come back below 1e-9.
- The crossover near 3e-11 in the F22/F23 open item was between ML5n129q + q122 and the F22 degree-4 elements. F25/F26 replaced both sides, which moved it to about 1e-9.

Lesson: once the Bloch constant is flat (F26), a mesh rate extrapolated from N = 12 was accurate to a few percent out to N = 16. The rate jumps of F22 came from rules whose constant varies over the band.

Files: `results/meshhp_ML4n88dSR_a91_N{10,12,14,16}.{json,log}`, `results/meshhp_F28{,_N16}.sh`, `results/meshhp_F28.times`, `results/cost_table_F28.json`.

## F29. Proven face-move spaces and ML5n129q-R: the dd rate objective gives the cheapest element below about 1.5e-9 (0.83–0.91× the previous best); A91 and MPC203 decomposed (chiral orbits); a rule for ML5n156a-A (proven spaces; verified rules; numerical costs)

This follows up the F26 open item.

**Space certificates (proven)** (`src/certify_space.py`, python-flint exact rationals and arb balls; `results/certify_space_{ML4n88dSR,ML4n88dS,ML5n129qS}.{json,log}`). The nodes and weights of ML4n88d and ML5n129q were proven in F22/F23 (Krawczyk box, radius 1e-30). The optimized spaces were only float rows. The tool proves that a space U* within a computed distance of the float rows makes a valid element with those nodes and weights:
- Structure, exact: U* = P_p + the 24 images of each lift v_o + f_o + the 24 images of each irrep bubble h_s. Here f_o lies in a rational basis of (bubbles + face functions)^{H_o}, h_s in the r-isotypic, K_r-fixed bubbles, and the lift coefficients in an exact null space of all lift relations (left null space of [P_p; g·v_o], and of its face-trace columns). The null space is found from random combinations of the relations and then checked exactly against every relation. Then P_p ⊂ U*, S4-invariance, dim U* ≤ n and face-trace dimension ≤ (number of face nodes) hold by construction. P_p and the v_o lie in the own space U0 (checked exactly), so they are exact by the node certificate.
- Exactness at the true nodes: E(f q) depends on the nodes only through the moment errors e_λ = E(m_λ) of degree D + p − 2. These vanish exactly on Sym(U0·P_{p−2}) (the node certificate), so e = Ψε with ε free (12 of 27 at degree 4, 15 of 39 at degree 5). Each exactness row is then ε·C_r with C_r exact rational. Rows that are rational combinations of others are dropped (49 → 22 at degree 4, 133 → 51 at degree 5). The float solution is projected onto the rest with a verified linear solve (Arb, preconditioned) over the whole node box.
- Lower bounds: the nodal matrix of n chosen generators and the face-trace matrix at the face nodes are nonsingular over the box (arb). So dim U* = n, the nodes are unisolvent, and the face trace is unisolvent on its nodes (conformity).

| Space | n | Exact relations | Lift coefficient shift | Exactness rows (independent) | Nodal / face check | Time |
|---|---:|---:|---:|---|---|---:|
| ML4n88d-SR (F26) | 88 | 125 + 178 | 1.6e-12 | 49 (22) | nonsingular / 25 face nodes | 52 s |
| ML4n88d-S (F25) | 88 | 125 + 178 | 1.6e-12 | 49 (22) | nonsingular / 25 | 52 s |
| ML5n129q-S (F25) | 129 | 182 + 263 | 6.8e-9 | 133 (51) | nonsingular / 33 | 161 s |

**Correction (GitHub issue 9 and PR 10, @JfowlerSIAI).** The first version of the projection rounded a norm to double before subtracting it from 1, so its error bound could be too small when constraint rows are nearly parallel. The solve now uses Arb directly (`src/certify_space_test.py`). All five space certificates of F29 and the C7 certificate of F30 were re-run with the fixed code and still hold; the archived files and the numbers here are from those runs. The ML5n129q runs need `--rho 12`.

With these and ML5n129q-R (below), the cheapest elements at every measured error are proven elements, not just verified ones. The stiffness rules (A91, q209) remain verified in double (C6–C8), as before. ML5n156a has no node certificate, so its spaces cannot be certified this way.

**A91 and MPC203 decomposed** (`src/stiffness_chiral.py`). These atlas rules are only rotation-invariant (group A4): besides S4 orbits they have 12-point orbits with four distinct coordinates (A91: 6, MPC203: 14), whose mirror images are not in the rule. `orbit_decomposition` now returns these as orbit type R12. An A4 rule must also be exact on the alternating polynomials Δ·Sym, whose integrals are 0. `ChiralProblem` adds these rows, Σ over R12 orbits of 12·w·alt_λ(rep) = 0 for λ with 4 distinct parts (6 at degree 11, 11 at degree 13). The Jacobian was checked by central differences (2e-10 relative). The S4 tools (`stiffness_elim.to_problem`, `rule_points`, `add_orbits`) accept R12.
- At full degree 11, A91 is isolated: 33 equations (27 symmetric + 6 alternating), 33 unknowns. So on ML4n88d-SR (C8 = full degree 11) A91 has no family of its own.
- MPC203 has a 1-parameter family at degree 15 and a 23-parameter family at degree 13 (= C8 of ML5n129q-S and ML5n156a-A).

**A91 grown by one orbit on ML4n88d-SR** (`results/rate_F29.sh 4`, compass search, rate objective over kh 0.5–2.5; the start scores 0.390 on this objective):

| Added orbit | Points | Final | λ_max | Worst constant |
|---|---:|---:|---:|---:|
| R12 | 103 | **0.3772** | 2,668 | 7.4e-10 |
| I4 | 95 | 0.3871 | 2,608 | 7.9e-10 |
| I24 | 115 | 0.3899 (no move) | 2,599 | 8.1e-10 |

The A91 + R12 rule passes C6–C8 for ML4n88d-SR (min weight × n 0.167, min barycentric 0.010, full degree 11 to 1.3e-15, spurious-free). Its 3% gain is below the resolution of the mesh comparison. On the fixed space, A91 is close to the best rule of its size class.

**Rules for ML5n156a-A** (`results/stiffness/rate/ML5n156aA_{rules,exact}.{json,log}`; ks 0.5–3, rate score over kh 0.75–1.25). C8 has full degree 13 (39 equations), so every degree-13 rule qualifies, q209 included.

| Rule | Points | λ_max | Rate score |
|---|---:|---:|---:|
| exact | | 83,229 | **4.30** |
| CH248 | 248 | 84,185 | 4.30 |
| JS264 | 264 | 82,581 | 4.55 |
| JS304 / MPC245 | 304 / 245 | 83,200 / 83,731 | 4.61 / 4.64 |
| q209 (F26) | 209 | 84,986 | 4.72 |
| MPC203 | 203 | 83,720 | 4.87 |
| CH209 | 209 | 82,719 | 5.53 |

No fixed rule beats exact stiffness: λ_max barely moves, and under-integration raises the constant. Along CH209's degree-13 family (slack 15; `rate_F29.sh 6`, compass search, objective over kh 0.75–2, 60 iterations), the score falls from 5.53 to 3.44. The end point is too close to the family's edge (min weight × n 0.0048, min barycentric 2.0e-5). CH209 itself has a point at 1.0e-3, so F26's barycentric margin of 5e-3 cannot be had in this family. **q209n** (step 29 of 36; `results/stiffness/ML5n156aA-stiffness-q209n.json`) keeps min weight × n 0.113 (CH209: 0.087) and min barycentric 1.7e-4. It passes C6–C8 for ML5n156a-A (full degree 13 to 1.8e-15, spurious-free; `results/stiffness/verify_F29.jsonl`) and scores **3.456** (λ_max 86,323, C(0.75) 2.0e-12): 0.80× exact stiffness. That makes ML5n156a-A + q209n level with ML5n129q-S, but well behind ML5n129q-R (2.68), so it was not mesh-tested.

**Degree-5 space optimization with the dd rate objective: ML5n129q-R (proven), the cheapest element below about 1.5e-9** (`spaceopt.py --objective rate`; `results/spaceopt_rate_n129q_k6.{json,log}`). The objective is F23's rate score n·√λ_max·Cmax^(2/p), with Cmax the worst |δ|/kh^(2p) over the 14 rate directions. δ comes from dd Rayleigh quotients (`space_hp`/`bloch_hp`, about 7 s per candidate with 5 ks). It reproduces `space_hp.py`/`bloch_hp.py` (3.6147 for ML5n129q-S, 3.3899 with q209). Runs: ML5n129q kmax 6 face moves from ML5n129q-S, kref 0.5, 0.75, 1, 1.25, 2, ES λ = 20 on 10 workers, about 35 s per generation.
- Exact stiffness, 300 generations: 3.70 → 2.745 on its own objective, still falling by about 0.5% per 20 generations at the end. This is **ML5n129q-R**.
- q209 in the loop: 3.48 → 2.974 at generation 80, level with the exact run at the same point (stopped; `results/spaceopt_rate_n129q_k6_q209{.log,_g80.json}`).

Double-double rate scores (`results/space_hp_n129q_rate{,_g100}.json`, `results/stiffness/rate/ML5n129qR_q209_g80.json`; band 0.75–1.25):

| Space | λ_max | C(0.5) | C(1) | C(2) | C(3) | Rate score |
|---|---:|---:|---:|---:|---:|---:|
| ML5n129q-S (F25) | 23,326 | 2.4e-11 | | 1.5e-11 | 2.3e-11 | 3.61 |
| ML5n129q-S + q209 (F26) | 23,812 | 2.0e-11 | | 1.2e-11 | 2.9e-11 | 3.39 |
| q209 loop, generation 80, + q209 | 23,407 | 1.4e-11 | 1.3e-11 | 1.4e-11 | 3.4e-11 | 2.94 |
| exact, generation 100 | 22,876 | 1.4e-11 | 1.3e-11 | 1.4e-11 | 3.2e-11 | 2.90 |
| **ML5n129q-R** (exact, generation 300) | **22,978** | 1.2e-11 | 1.05e-11 | 1.2e-11 | 3.1e-11 | **2.68** |

The small-kh constant is 2.1× below ML5n129q-S's at the same λ_max. The objective stops at kh 2, and above it the constant rises to the old level (kh 3: 3.1e-11 against 2.3e-11).

ML5n129q-R passes `verify_space.py` (P5 ⊂ U 5e-13, exactness 4.0e-15, nodal condition 46, face trace 33 on 33, λ1 error 1.6e-7 at N = 2) and is **proven** by `certify_space.py` (lift coefficient shift 6.8e-9, nodal and face matrices nonsingular over the box; `results/certify_space_ML5n129qR.{json,log}`, also the generation-100 point `_g100`).

**Mesh test** (`results/mesh_F29.sh`: `cost_compare.py --space`, Lanczos, N = 3–5; `mesh_hp.py --space`, refined, N = 6–9, double in parentheses; 11 modes):

| N | ML5n129q-R | Generation 100 | ML5n129q-S (F25) | R / S |
|---|---|---|---|---:|
| 3 | 4.26e-6, 1.22e9 | 4.38e-6 | 3.73e-6 | 1.14 |
| 4 | 1.50e-7, 3.88e9 | 1.60e-7 | 1.06e-7 | 1.42 |
| 5 | 9.58e-9, 9.47e9 | 1.08e-8 | 7.18e-9 | 1.33 |
| 6 | 8.66e-10 (8.66e-10), 1.97e10 | 1.08e-9 | 1.29e-9 | 0.67 |
| 7 | 1.65e-10 (1.68e-10), 3.64e10 | 2.01e-10 | 2.93e-10 | 0.56 |
| 8 | 4.62e-11 (4.95e-11), 6.22e10 | 5.56e-11 | 8.04e-11 | 0.57 |
| 9 | 1.48e-11 (1.62e-11), 9.96e10 | 1.78e-11 | 2.55e-11 | 0.58 |

Mesh rates 12.0, 10.6, 9.9, 9.65 from N = 5 on. At N = 3–5 the 11 modes sit at kh ≈ 2–3.6, outside the objective's band, and R loses 14–42%. From N = 6 on it has 0.56–0.67× ML5n129q-S's error at the same cost (within 1%).

**Cost at equal error** (`cost_table.py`, `results/cost_table_F29.json`; degree 4 as in F28; * = extrapolated; ratios use unrounded costs):

| Error | ML4n88d-SR + A91 | ML5n129q-S | ML5n129q-S + q209 | **ML5n129q-R** | R / previous best |
|---|---:|---:|---:|---:|---:|
| 1e-8 | **5.9e9** | 8.6e9 | 9.0e9 | 9.3e9 | |
| 3e-9 | **1.2e10** | 1.4e10 | 1.4e10 | 1.3e10 | |
| 2e-9 | **1.4e10** | 1.6e10 | 1.6e10 | 1.5e10 | |
| 1e-9 | 2.1e10 | 2.2e10 | 2.1e10 | **1.9e10** | 0.91 |
| 3e-10 | 4.0e10 | 3.6e10 | 3.4e10 | **2.9e10** | 0.85 |
| 1e-10 | 7.2e10 | 5.7e10 | 5.4e10 | **4.5e10** | 0.83 |
| 5e-11 | 1.0e11 | 7.6e10 | 7.3e10* | **6.0e10** | 0.83 |
| 3e-11 | 1.3e11 | 9.4e10 | 9.0e10* | **7.4e10** | 0.83 |
| 2e-11 | 1.7e11* | 1.1e11* | 1.1e11* | **8.8e10** | 0.83 |

- ML5n129q-R is the cheapest element below about 1.5e-9. It is 0.83–0.91× the previous best (ML5n129q-S, with or without q209) from 1e-9 to 2e-11, and the 2e-11 value is now measured. The degree-4/5 crossover moves from about 1e-9 (F26/F28) to about 1.5e-9.
- F26's conclusion that rule-in-the-loop optimization does not help at degree 5 came from the float objective at kh 2–2.5. With the band-matched dd objective, the space itself gains 26% in rate score, and q209 in the loop gives no more than exact stiffness.
- As at degree 4 in F26, matching the objective's band to the small-kh range is what pays. The price is a larger constant above kh 2, which only matters above 1e-8, where degree 4 is cheaper anyway.

**`spaceopt_seed.py` at kmax 5.** The seed failed for ML5n129q at kmax 5 because its rank threshold was relative to the largest singular value of a residual that was pure noise (every admissible triv bubble at kmax 5 already lies in the own space). With an absolute threshold, the seed reproduces the own space at kmax 5 (λ_max 54,418.5, `results/spaceopt_seed_n129q_k5_face.json`); kmax 6 is unchanged.

Files:
- Code: `src/certify_space.py`, `src/stiffness_chiral.py`; R12 in `src/stiffness_tables.py`, `src/stiffness_search.py`, `src/stiffness_elim.py`, `src/stiffness_family.py`; `--objective rate` in `src/spaceopt.py` (uncached candidates in `src/space_hp.py`); threshold fix in `src/spaceopt_seed.py`.
- Results: `results/certify_space_*.{json,log}`, `results/rate_F29.sh`, `results/stiffness/rate/fam4R_*`, `results/stiffness/rate/{ML5n156aA_*,fam156A_ch209*}`, `results/stiffness/ML5n156aA-stiffness-q209n.json`, `results/stiffness/verify_F29.jsonl`, `results/spaceopt_seed_n129q_k5_face.json`.
- ML5n129q-R: `results/spaceopt_rate_n129q_k6.{json,log}` (generation 100: `_g100.json`; q209 loop: `results/spaceopt_rate_n129q_k6_q209{.log,_g80.json}`), `results/space_hp_n129q_rate{,_g100}.json`, `results/verify_spaceopt_n129q_rate{,_g100}.log`, `results/mesh_F29.{sh,times}`, `results/cost_ML5n129qR{,_g100}_N345.{json,log}`, `results/meshhp_ML5n129qR{,_g100}_N{6,7,8,9}.{json,log}`, `results/cost_table_F29{,_g100}.json`.

## F30. A91 is proven, and ML4n88d-SR + A91 satisfies C6–C8 rigorously; the degree-4/5 crossover is at 1.6–1.8e-9 (proven rule and conditions; numerical crossover)

**A91 certificate (proven)** (`src/certify_rule.py`, python-flint arb balls at 320 bits; `results/stiffness/certify_rule_A91.{json,log}`). An A4-invariant rule integrates P_11 exactly iff it is exact on the A4-invariant homogeneous polynomials of degree 11: the 27 m_λ (λ ⊢ 11, at most 4 parts) and the 6 alt_λ (4 distinct parts). As F29 noted, A91's orbit system (C, 3 I4, I6, 6 R12) is then square: 33 rows, 33 unknowns. Newton from the stored rule converges quadratically (|F| 4.7e-9 → 6.6e-96; the start error is the 9-digit rounding of the I4/I6 parameters in `orbit_decomposition`). Krawczyk on the box of radius 1e-40 around that point passes, with |K − y| ≤ 3.0e-73. So the box holds exactly one solution, and over the box:
- every weight is ≥ 1.6526e-3 (× n = 0.150) and every barycentric coordinate is ≥ 1.0384e-2, so all 91 points are strictly interior;
- the 4 coordinates of each R12 representative differ by ≥ 3.5e-3, and every pair of the 91 points is at squared distance ≥ 7.2e-3 (corrected, see below), so the orbit types are as stated and the rule has 91 distinct points.

The certified zero matches the stored atlas rule to 3.7e-16 in every point and 1.1e-16 in every weight, and its float exactness error on all monomials of degree ≤ 11 is 6.7e-16 (degree 12: 5.8e-4).

For ML4n88d-SR, C8 is all of P_11 (F26/F29), so C6 (positive weights) and C8 hold rigorously for ML4n88d-SR + A91.

**Correction (GitHub issue 7, @JfowlerSIAI; fix in PR 11, @financeprofessormckee).** This finding first gave the squared distance as ≥ 1.2e-2. The code squared arb differences with `** 2`, which returns NaN when a ball contains zero, and the minimum then silently skipped 318 of the 4,095 pairs, including the 12 closest. The true bound is 7.2359e-3. All 91 points are still distinct, so the certificate stands. All reported bounds are now rounded outward (`src/test_certify_rule.py`), and the archived certificate was regenerated.

**C7 for ML4n88d-SR + A91 (proven)** (`certify_space.py --rule RULE --rule-degree D`; `results/certify_c7_ML4n88dSR_A91.{json,log}`, 36 s). C7 requires that the quadrature stiffness Σ_q w_q ∇φ_i(x_q)·∇φ_j(x_q) have nullity 1. With positive weights, that is the same as: the only u ∈ U* with ∇u(x_q) = 0 at all 91 points are the constants. The check runs after the F29 space certificate, in the same arb session:
- The basis is the 88 picked generators of U*, whose coefficient boxes come from the space certificate. They are a basis because their nodal matrix is nonsingular over the box (F29).
- The points are A91's Krawczyk boxes (above).
- In barycentric coordinates the tangential derivatives D_i f = ∂_i f − ∂_0 f (i = 1, 2, 3) are an invertible linear image of the gradient. So G, the 273 × 88 matrix of D_i of the generators at the points, has the same kernel as the gradient map. Every entry is a ball of radius ≤ 1.8e-16.
- Constants lie in U* (P_4 ⊂ U*), so rank G ≤ 87. Floats choose an 87 × 87 minor: drop the column with the largest null-vector entry, then pivoted QR on the rows (column-scaled condition 4.9e3). arb proves this minor nonsingular over all the boxes (inverse radius 1.7e-8), so rank G = 87.
- So the nullity is exactly 1 for the true rule and the true space. The float singular values of G are 11.1 … 2.2e-4, then 3e-17 for the constant.

**ML4n88d-SR + A91 is therefore a fully proven element–rule pair**: the nodes and weights (F22), the space (F29), the rule's exactness, positivity and interiority (above), and C6–C8. The degree-5 half of the current best pair, ML5n129q-R, uses exact stiffness and needs no rule.

**Crossover** (`src/crossover_F30.py`, `results/crossover_F30.log`). The input is the measured meshes of F28 (ML4n88d-SR + A91, N = 2–16) and F29 (ML5n129q-R, N = 3–9), the same curves as `cost_table_F29.json`. The two cost curves cross once between 5e-9 and 3e-10:

| Interpolation (degree 4 / degree 5) | Crossover error |
|---|---:|
| piecewise linear / piecewise linear (as `cost_table.py`) | 1.63e-9 |
| 3-point quadratic / 3-point quadratic | 1.77e-9 |
| linear / quadratic | 1.77e-9 |
| quadratic / linear | 1.63e-9 |

The spread comes from the degree-5 curve, whose N = 5 and N = 6 meshes (9.6e-9 and 8.7e-10) bracket the crossover. The degree-4 meshes N = 8–10 sit closer together around it. The cost ratio (degree 4 / degree 5) is 0.86 at 3e-9 and 1.12 at 1e-9, so the two elements are within 15% of each other across that range. F29's "about 1.5e-9" becomes **1.6–1.8e-9**.

## F31. Widening ML5n129q-R's objective to kh 3 does not pay: the space trades its small-kh constant for kh 3 and ends level with ML5n129q-S (numerical, negative)

This tests the F29 open item: a band reaching kh 3 might win back N = 3–5 without losing the small-kh gain.

**Run** (`spaceopt.py --objective rate --kref 0.5,0.75,1,1.25,2,3`, otherwise as F29: ML5n129q kmax 6 face moves, exact stiffness, ES λ = 20, σ 0.02, 10 workers; `results/spaceopt_rate_n129q_k6_kh3.{json,log}`). The warm start is ML5n129q-R. With F29's kref it reproduces R's 2.7454; on the new objective R scores 4.021. The objective falls to 3.80 at generation 20, 3.57 at 60, and 3.541 at 150. It is flat after generation 60, so the run has converged.

**Double-double constants** (`space_hp.py`, `results/space_hp_n129q_rate_kh3.{json,log}`; band 0.75–1.25; ML5n129q-S from F29):

| Space | λ_max | C(0.5) | C(1) | C(2) | C(2.5) | C(3) | Rate score |
|---|---:|---:|---:|---:|---:|---:|---:|
| ML5n129q-S (F25) | 23,326 | 2.4e-11 | | 1.5e-11 | | 2.3e-11 | 3.61 |
| **ML5n129q-R** (F29) | 22,978 | **1.18e-11** | **1.05e-11** | **1.18e-11** | 2.12e-11 | 3.06e-11 | **2.68** |
| kh-3 band, generation 150 | 23,046 | 2.22e-11 | 1.90e-11 | 1.31e-11 | **1.19e-11** | **2.21e-11** | 3.46 |

- The kh-3 constant falls by 28% (3.06e-11 → 2.21e-11), but the constant from kh 0.5 to 1.25 rises by 1.8–1.9×. The worst constant moves from kh 3 to kh 0.5.
- The result is almost ML5n129q-S again: it is 5–13% below S's constants at every listed kh, at the same λ_max. Within this space family, one space cannot have both R's small-kh constant and S's constant near kh 3.
- Small kh (N ≥ 6, errors below about 1e-9) sets the cost table. There, error scales as C and cost at equal error as C^(2/p) = C^0.4, so this space would cost about 1.29× R. Where it would beat R (N = 3–5, errors above about 1e-8), ML4n88d-SR + A91 is already 0.6–0.7× ML5n129q-S (F29 table). So no mesh test was run: the space cannot change which element is cheapest at any error.

ML5n129q-R stays the degree-5 element of the best pair. To improve on R near kh 3, the space family itself would have to change (kmax 7, or a different own space), not the objective's band.

## F32. Degree 6 with the rate score and face moves: ML6n272-K (λ_max 6× lower, same constant) is 0.41× the previous best degree-6 pair, but still 2.7× ML5n129q-R at 2e-11; the degree-5/6 crossover is far below double-precision reach (verified spaces and conditions; numerical costs)

This follows up the F22/F23/F28/F29 open item: the rate objective of F23 at degree 6, with refined meshes.

**Rate scores of the F21 pairs** (`bloch_hp.py`, kh 0.5–3, band 0.75–1.25; `results/stiffness/rate6/`):

| Pair | λ_max | C(0.5) | C(1) | C(3) | Local rate | Rate score |
|---|---:|---:|---:|---:|---|---:|
| ML6n298 + CH209 | 134,557 | 8.1e-13 | 6.8e-13 | 4.0e-13 | 11.5–11.8 | 39.5 |
| ML6n272 + q208 | 470,238 | 2.4e-13 | 2.3e-13 | 1.8e-13 | 11.7–12.0 | 46.4 |
| ML5n129q-R (F29) | 22,978 | 1.2e-11 | 1.05e-11 | 3.1e-11 | | **2.68** |

- Unlike A91 at degree 5 (F23), the degree-6 rules have constants that are flat within 2× over the whole band, at the nominal rate 12. A degree-6 rule cannot gain much by flattening its constant.
- Cost at equal error scales as score·e^(−2/p), and at p = 6 the constant enters only as C^(1/3). A 15× score gap therefore puts the crossover near (2.68/39.5)^15 ≈ 3e-18. The lever at degree 6 is λ_max (√λ), not C.
- The dd rate objective costs about 240 s per candidate at degree 6, mostly in the 40-digit Gauss–Jordan of `space_hp.lagrange_monomial_coeffs` on a 298×298 system. The float score (kh 2, 3; resolvable at degree 6, F21) costs about 19 s. Optimization therefore used λ_max and the float score, and the dd rate score only rated the end points.

**Face moves at degree 6** (F25's tool, never applied at degree 6; `spaceopt.py --face-moves`, ES λ = 16, 1 BLAS thread). Pass 1 is the λ_max objective with a full-degree rule in the loop: CH209 (degree 15) at kmax 7, CH248 (degree 16) at kmax 8, and exact stiffness at kmax 9 (no degree-17 rule).

| Element | kmax | Parameters | Start (own space) | λ_max, end of pass 1 |
|---|---:|---:|---:|---:|
| ML6n298 | 7, CH209 | 1,348 | 134,557 | 105,540 (flat from generation 200) |
| ML6n298 | 8, CH248 | 1,666 | 245,960 | 41,179 (generation 300; 35,744 at 400) |
| ML6n298 | 9, exact | 2,135 | 221,258 | 33,490 (generation 260) |
| ML6n272 | 8, CH248 | | 575,417 | **78,918** (flat from generation 300) |

Pass 2 (`--objective score --kref 2,3`) ran from the ML6n298 pass-1 points. With σ = 0.3 it found nothing better in 20 generations; with σ ≈ 0.05 it fell slowly (about 1% per 20 generations). On the float score the own space + CH209 is 2,676. At generation 100: kmax 8 + CH248 about 2,130 (0.80×; the log says 2,109, see the F9 note on issue 17), kmax 9 exact 1,963 (0.73×).

Double-double rate scores of the end points (`results/stiffness/rate6/ML6n298_k8score_g100_CH248.json`, `ML6n272_k8bloch_CH248.json`, `results/space_hp_n298_k9_score_g100.json`):

| Space + rule | λ_max | C(0.75) | C(1) | C(3) | Rate score |
|---|---:|---:|---:|---:|---:|
| ML6n298, kmax 8, score g100 + CH248 | 35,958 | 2.1e-12 | 2.0e-12 | 1.4e-12 | 28.8 |
| ML6n298, kmax 9, score g100, exact | 27,398 | 2.5e-12 | 2.3e-12 | 1.6e-12 | 26.7 (floor 3e-14, above δ at kh 0.5) |
| **ML6n272-K** (kmax 8, pass 1 only) + CH248 | **78,914** | **2.1e-13** | **2.2e-13** | **1.8e-13** | **18.6** |

- ML6n298's λ_max falls 3.7× but its constant rises 2.8× (as at degrees 4–5 in F25), so the score only gains 0.73×.
- ML6n272's face moves cut λ_max 6× (5.96× against q208) at an unchanged constant, even without a score pass. Its rate score is 0.40× ML6n272 + q208 and 0.47× ML6n298 + CH209. Why the λ_max objective does not hurt ML6n272's constant, when it does at ML4n88d, ML5n129q and ML6n298, was not investigated.

**Verification** (`results/verify_spaceopt_n{272,298}_k8.log`, `results/stiffness/verify_F32.log`):

| Space | P6 ⊂ U | Exactness on U·P4 | Nodal cond | Face trace | CH248: C6 min weight × n / min bary | C8 | C7 σ_{n−1}/σ₁, σ_n/σ₁ |
|---|---:|---:|---:|---|---|---|---|
| ML6n272-K | 2.1e-12 | 4.1e-14 | 104 | 49 on 49 | 0.085 / 1.7e-4 | full degree 16 | 2.8e-7, 2.6e-15 |
| ML6n298 kmax 8 g100 | 3.9e-15 | 1.2e-14 | 58 | 54 on 54 | 0.085 / 1.7e-4 | full degree 16 | 5.7e-7, 7.5e-16 |

The C7 gap is narrow (σ_{n−1}/σ₁ ~ 3e-7) but clear of the constant mode by eight orders. The spaces are float rows of degree 12 and are not certified (`certify_space.py` was not run at degree 6).

**Mesh test** (`results/mesh_F32.sh`, `mesh_F32b.sh`: `cost_compare.py --space --rule`, Lanczos, 11 modes; `results/meshhp_F32.sh`: `mesh_hp.py` refined, double in parentheses). (error, cost):

| N | ML6n272-K + CH248 | ML6n272 + q208 (F21) | ML6n298 k8 + CH248 | ML6n298 + CH209 (F21) |
|---|---|---|---|---|
| 3 | 2.40e-7, 1.01e10 | 2.54e-7, 2.46e10 | 1.67e-6, 8.18e9 | 4.88e-7, 1.55e10 |
| 4 | 8.21e-9, 3.19e10 | 8.48e-9, 7.78e10 | 6.53e-8, 2.59e10 | 2.06e-8, 4.94e10 |
| 5 | 5.88e-10, 7.79e10 | 5.94e-10, 1.90e11 | 4.87e-9, 6.32e10 | 1.57e-9, 1.21e11 |
| 6 | 6.71e-11 (6.81e-11), 1.62e11 | | 5.74e-10, 1.31e11 | |
| 7 | 1.05e-11 (6.07e-11), 2.99e11 | | | |

- ML6n272-K has q208's error at every N (within 4%) at 0.41× the cost. Its mesh rates are 11.7, 11.8, 11.9, 12.0.
- At N = 7 the double error (6.1e-11) is 6× the refined one: the double floor ε·λ_max is 2.9e-11 relative there. Degree-6 errors below about 1e-10 need `mesh_hp.py`. N = 7 (366k unknowns, 12 threads) took 68 min of Lanczos and 70 s of refinement, beside N = 6.
- ML6n298 k8 has 3.1–3.4× CH209's error at 0.52× the cost: about 0.78× at equal error, as its 0.73× score predicts.

**Cost at equal error** (`cost_table.py`, `results/cost_table_F32.json`; * = extrapolated; ratios use unrounded costs):

| Error | ML5n129q-R | ML6n298 + CH209 | ML6n272 + q208 | ML6n298 k8 + CH248 | **ML6n272-K + CH248** | Best degree 6 / degree 5 |
|---|---:|---:|---:|---:|---:|---:|
| 1e-7 | **4.4e9** | 2.8e10 | 3.4e10 | 2.2e10 | 1.4e10 | 3.1 |
| 1e-8 | **9.3e9** | 6.4e10 | 7.4e10 | 4.9e10 | 3.0e10 | 3.2 |
| 1e-9 | **1.9e10** | 1.4e11* | 1.6e11 | 1.1e11 | 6.5e10 | 3.5 |
| 1e-10 | **4.5e10** | 3.2e11* | 3.5e11* | 2.4e11* | 1.4e11 | 3.1 |
| 2e-11 | **8.8e10** | 5.5e11* | 5.9e11* | 4.1e11* | 2.4e11 | 2.7 |
| 1e-12 | **3.0e11*** | 1.6e12* | 1.6e12* | 1.1e12* | 6.5e11* | 2.1 |
| 1e-13 | **7.9e11*** | 3.5e12* | 3.5e12* | 2.5e12* | 1.4e12* | 1.8 |

**Consequence.**
- ML6n272-K + CH248 is the cheapest degree-6 element at every error: 0.40–0.41× ML6n272 + q208 and 0.44–0.49× ML6n298 + CH209 (the F21 best). It is measured down to 1e-11.
- Degree 5 (ML5n129q-R) stays 2.7–3.5× cheaper from 1e-7 to 2e-11, where both are measured. The ratio falls about 13% per decade of error (rates 12 against 9.65). Extrapolated, it reaches 1 near 1e-17 to 1e-18, far below double-precision reach. The rate-score model (crossover near (2.68/18.6)^15 ≈ 2e-13) is about 2× more optimistic than the meshes, as it already was for ML6n298 + CH209 (score-predicted ratio 3.7, measured 7.5 at 1e-9).
- So at every error a double-precision computation can reach, the cheapest elements remain ML4n88d-SR + A91 above 1.6–1.8e-9 and ML5n129q-R below it. Degree 6 would need about 3× less λ_max at its current constant to become competitive at 1e-12.

**Bug fixed: `spaceopt.py` at kmax 9 (D = 13).** Every candidate failed the face-trace check, so the F15 kmax-9 run (`results/spaceopt_bloch_n311_k9.log`) and the first kmax-9 run here never moved from their start. The irrep slots are rows of V = Afull·(P_r R_K). Since rowspace(Afull) is S4-invariant and P_r R_K is a projector, the singular values of V are 0 or 1. At D = 13, noise values of about 4e-9 passed the 1e-9 cut and added non-bubble rows that leaked 1e-5 into the face trace. The cut is now 1e-6. The bubble pool is also restricted to bubble monomials, which is the same span in exact arithmetic. ML4n88d-SR, ML5n129q-R and the degree-6 seeds at kmax 7 and 8 reproduce their space rows to 3e-14.

Lessons:
1. At degree p, cost at equal error depends on the error constant only as C^(2/p). Rate objectives, which pay at degrees 4–5, matter little at degree 6; λ_max does.
2. A λ_max-only face-move pass does not always inflate the constant: at ML6n272 it left it unchanged. Score every pass-1 end point before running a score pass from it.
3. When stopping runs by command-line match, match on `--out`, not on a path that may appear in another run's `--init`. One stop here also caught the score run started from that checkpoint, which then resumed from its own checkpoint.

Files:
- Code: `src/spaceopt.py` (irrep-slot cut, bubble pool).
- Spaces: `results/spaceopt_bloch_n272_k8_face_ch248{.log,_last.json}` (ML6n272-K), `results/spaceopt_score_n298_k8_face_ch248{.log,_part1.log,_sig03.log,_g40.json,_g100.json,_last.json}`, `results/spaceopt_score_n298_k9_face{.log,_g100.json,_last.json}`, `results/spaceopt_bloch_n298_k{7,8,9}_face*` (pass 1), `results/spaceopt_seed_n{298,272}_k*_face.{json,log}`.
- Scores: `results/stiffness/rate6/*.{json,log}`, `results/space_hp_n298_k9_score_g100.{json,log}`.
- Verification: `results/verify_spaceopt_n{272,298}_k8.log`, `results/stiffness/verify_F32.log`.
- Meshes: `results/mesh_F32{,b}.sh`, `results/meshhp_F32.sh`, `results/mesh_F32.times`, `results/meshhp_F32.times`, `results/cost_ML6n{298,272}K8_ch248_N*.{json,log}`, `results/meshhp_ML6n272K8_ch248_N{6,7}.{json,log}`, `results/cost_table_F32.json`.

## F33. Free-space search: a 72-node degree-5 and a 44-node degree-4 element exist (proven rules); ML5n106 is the cheapest element below about 8e-9 (numerical costs)

This follows up the prior-art check: applying the space-as-variable idea to the 45-node degree-4 SBP node set of Hicken, Del Rey Fernandez and Zingg (2016) gave a valid element below our 60-node "minimum". All earlier searches fixed the polynomial space first.

**Existence criterion** (proof in the docstring of `src/certify_freespace.py`; @JfowlerSIAI found the same criterion independently, with a different proof, in GitHub issue 5). A positive S4-invariant rule with distinct nodes carries a conforming degree-p element with the accuracy condition if it is exact on P_{2p-2}, has at least p+1 nodes per closed edge, and P_p is injective on the closed-face nodes and on all nodes. The remaining functions are bubbles of high enough degree. So the search needs only 9 / 15 / 23 invariant equations at p = 4 / 5 / 6.

**Smallest elements found** (`src/freespace_search.py`, multi-start LM over all node patterns within its orbit-count caps):

| Degree | Before | Now | Interior/face pattern | Coverage below it |
|---|---:|---:|---|---|
| 4 | 60 (45 from the SBP nodes) | **44** | edge 3, F3, I4 I6 | no solution at 39-43 nodes (4,096 starts per pattern) |
| 5 | 115 | **72** | edge 4, F3 F3, I4 I4 I12 | no solution at 64-71 nodes (4,096 starts per pattern) |
| 6 | 238 | none found | | nothing to 118 nodes (4,096 starts), nor at 119-150 with at most 6 free parameters (2,048 starts); no edge enrichment tried |

"No solution" is a failed search, not a proof (at degrees 4 and 5 it is proven in F36). Certified (Krawczyk radius 1e-40, positivity, distinctness, both ranks): ML4n44, ML4n62, ML5n72, ML5n106, ML5n107 (`results/freespace/cert_*.json`).

**The smallest elements are not the cheapest.** With a plain P_p face trace the dispersion constant barely depends on nodes or space (about 1.9e-9 at degree 5, against 7.8e-12 for ML5n129q-R at kh 1.5), so ML5n72 scores about 3x worse than ML5n129q-R. Enriched edges and faces are needed. Nodes and space were therefore optimized together (`src/freespace_joint.py`: ES along the rule's solution family, L-BFGS with analytic gradients over all equivariant admissible perturbations, face functions included).

Cost at equal error (`cost_table_F33.json`; exact stiffness for the new elements; * = extrapolated):

| Error | ML4n62 | ML4n88d-SR + A91 | ML5n106 | ML5n107 | ML5n129q-R |
|---|---:|---:|---:|---:|---:|
| 1e-3 | **2.8e7** | 5.0e7 | 6.2e7* | 1.5e8* | 1.9e8* |
| 1e-4 | **8.4e7** | 9.8e7 | 1.6e8* | 3.4e8* | 4.1e8* |
| 1e-5 | 2.8e8 | **1.9e8** | 3.9e8* | 7.9e8 | 9.1e8* |
| 1e-6 | 9.0e8 | **4.5e8** | 9.8e8 | 1.8e9 | 2.0e9 |
| 1e-7 | 2.9e9* | **1.5e9** | 2.5e9 | 4.0e9 | 4.4e9 |
| 1e-8 | 9.5e9* | **5.9e9** | 6.1e9 | 8.3e9 | 9.3e9 |
| 3e-9 | 1.8e10* | 1.2e10 | **9.8e9** | 1.2e10* | 1.3e10 |
| 1e-9 | 3.1e10* | 2.1e10 | **1.5e10*** | 1.6e10* | 1.9e10 |

- ML5n106 (edge 5, F1 F6 F6, I4 I4 I12; lambda_max 2,842 against 22,978) is measured at N = 4-8, down to 1.03e-9. It costs 0.49-0.8x ML5n129q-R, and the degree-4/5 crossover moves from 1.6-1.8e-9 to about 8e-9. Four seeds reached the same score within 1%.
- ML5n107 (F1 F3 F3 F6, I1 I4 I4 I12) was still improving when stopped; its kh 1.5 score is lower (378 against 456).
- At degree 4 no smaller element beat ML4n88d-SR + A91 between 1e-5 and 1e-8. ML4n62 is cheaper above about 5e-5. The 77-81 node elements were still improving when stopped (scores 86-117 against 67).

**Status.** The final spaces are float and verified at random points (`freespace_verify.py`: nodal, trace, equivariance, P_p and accuracy errors at most 1.2e-12), not certified; existence of some space at these nodes is proven. No stiffness rule was sought for any new element, and degree 6 needs a stronger search.

**Consequence for the paper.** "Nothing below 60 nodes", "no degree-five element below 115 nodes" and the equation-deficit explanation hold only for prescribed spaces. The best degree-5 element, the crossover and the cost table change.

Files: `src/freespace_{search,opt,rank,joint,mesh,show,verify}.py`, `src/certify_freespace.py`; `results/freespace/` (`best_*.json` elements with nodes, weights and nodal basis; `cert_*.json`; `mesh_*.json`; `rules_summary.jsonl`, `joint_summary.jsonl`; search logs). Raw search output is on disk only.

## F34. Joint optimization with exact gradients: on the regular mesh degree 4 costs 0.35-0.56x the old best at 1e-8 to 1e-9, but on distorted cube meshes it is no better; degree 5 keeps a gain of 0.5-0.7x with 107 nodes (numerical)

Follows F33. The question was whether the unconverged elements improve further, and whether a stiffness rule helps them.

**Optimizer.** `src/freespace_grad.py` moves the nodes along the rule manifold by BFGS; the envelope theorem gives the node gradient without re-optimizing the space. `src/freespace_newton.py` optimizes the space by trust-region Newton with the exact Hessian (checked against differences of the gradient: 4e-5 to 8e-5). A stiffness rule can sit in the objective, with C8 imposed as linear constraints (`--rule`).

**Three pitfalls met.**
1. F33's objective used 7 directions. A strong optimizer exploits that (score 42 on those 7, 86-134 on others). It now uses 18 directions over the mesh's symmetry domain; held-out directions agree.
2. kh must stay below pi (aliased branch). At degree 5, kh 1.5 is at the roundoff floor of the objective, so the final runs use kh 2 and 2.75.
3. The Bloch score on the Kuhn mesh rewards error cancellation. Below the tuned band the constant rises again (88 nodes: score 15-17 at kh 1.5-3, 39 at kh 0.75, against 64 for ML4n88d-SR + A91), and mesh errors can dip by a sign change (ML5n107b: 1.5e-9 at N = 5, 1.8e-9 at N = 6; N = 5 is left out of the table).

**Regular mesh, cost at equal error** (`src/freespace_table.py`, `cost_table_F34.json`; 11 Dirichlet modes; * = extrapolated):

| Error | ML4n88h | ML4n77 + A91 | ML4n88d-SR + A91 | ML5n102 | ML5n107b | ML5n106 | ML5n129q-R |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-5 | 2.6e8 | 3.9e8 | 1.9e8 | 3.1e8* | 4.0e8* | 3.9e8* | 9.1e8* |
| 1e-6 | 5.7e8 | 7.3e8 | 4.5e8 | 7.9e8 | 9.2e8* | 9.8e8 | 2.0e9 |
| 1e-7 | 1.4e9 | 1.8e9 | 1.5e9 | 2.0e9 | 2.1e9 | 2.5e9 | 4.4e9 |
| 1e-8 | 3.3e9 | 4.4e9 | 5.9e9 | 5.1e9* | 4.9e9 | 6.1e9 | 9.3e9 |
| 3e-9 | 5.0e9 | 7.2e9 | 1.2e10 | 8.2e9* | 7.7e9 | 9.8e9 | 1.3e10 |
| 1e-9 | 7.3e9 | 1.1e10* | 2.1e10 | 1.3e10* | 1.3e10 | 1.5e10* | 1.9e10 |

ML4n88h has ML4n88d's node pattern with new nodes and a kmax 7 space, exact stiffness, lambda_max 2,127. ML4n77 uses the 91-point rule. On this mesh degree 4 is the cheapest measured degree down to about 6e-10.

**Distorted meshes** (`src/freespace_irregular.py`: interior vertices moved by up to 0.1 h per axis, same meshes for every element; error, cost):

| Element | N = 5, seed 1 | N = 5, seed 2 | N = 6, seed 1 | N = 6, seed 2 | N = 7, seed 1 | N = 8, seed 1 |
|---|---|---|---|---|---|---|
| ML4n88d-SR + A91 | 7.1e-8, 1.74e9 | | 2.3e-8, 3.54e9 | 3.0e-8, 3.89e9 | 5.1e-9, 7.0e9 | 1.5e-9, 1.21e10 |
| ML4n88n | 2.0e-7, 1.60e9 | | 3.2e-8, 3.45e9 | 4.5e-8, 3.48e9 | 6.5e-9, 6.7e9 | 1.9e-9, 1.12e10 |
| ML4n88h | 1.6e-7, 1.49e9 | | 6.2e-8, 3.12e9 | 8.2e-8, 3.28e9 | 1.4e-8, 6.1e9 | |
| ML5n102 | 2.2e-7, 1.86e9 | 1.1e-7, 1.83e9 | 3.8e-8, 3.91e9 | | | |
| ML5n106 (F33) | 1.8e-7, 2.43e9 | 8.1e-8, 2.52e9 | | | | |
| ML5n107b | 2.4e-8, 4.66e9 | 6.2e-8, 4.77e9 | 4.0e-9, 9.95e9 | | 5.7e-10, 1.94e10 | |
| ML5n129q-R | 1.6e-8, 1.05e10 | 2.0e-8, 1.06e10 | | | | |

- **Degree 4:** the regular-mesh gain does not carry over to the cube at 0.1 h. ML4n88d-SR + A91 is cheaper at coarse and middle errors, and ML4n88n comes within 3-8% at 5e-9 to 2e-9 (scaled at rate 8) without overtaking it. At 0.2 h the 88-node element of the first pass (ML4n88g) has 0.73-0.75x the error of ML4n88d-SR + A91 at N = 5-6, for 0.93-0.95x the cost.
- **Interior dispersion** on distorted periodic blocks (`src/freespace_supercell.py`, 2x2x2 cells, kh 2, 4 directions, 2 seeds): score 56 (ML4n88g) against 98 at 0.12 h, and 157 against 263 at 0.22 h, so 0.57-0.60x. The gain is therefore not only a lattice effect. The cube is two wavelengths wide, so a boundary effect is the likely reason it shows less there; this was not tested separately.
- **Degree 5:** ML5n107b costs about 0.5x (seed 1) and 0.7x (seed 2) of ML5n129q-R at equal error at N = 5 (scaled at rate 10). ML5n106's F33 advantage also holds (about 0.4-0.55x at 0.1 h).
- On these meshes degree 4 and degree 5 (ML5n107b) meet at about 6e-10 (ML4n88d-SR + A91 extrapolated from 1.5e-9).

**Stiffness rules.** With A91 in the loop at kmax 5, ML4n77 scores 38 against 44 for exact stiffness at kmax 7; it still needs 0.005 as minimum weight times n (the floor). It loses to the 88-node elements with exact stiffness on both mesh families. No rule was tried at degree 5.

**Status.** The rules of ML4n77, ML4n88{g,h,n}, ML5n102, ML5n107{a,b} are certified (`cert_*.json`, existence of an element). The final spaces are float and pass `freespace_verify.py` (all errors at most 2e-12). ML4n88g/h/n and ML5n107a had not converged when stopped; ML5n102 and ML5n107b had (independent starts within 1%). The pattern screens (122 at degree 4, 149 at degree 5) were stopped: too short to rank patterns.

**Consequence.** The paper's degree-4 element survives as the robust choice; its degree-5 element is superseded by ML5n107b and ML5n106. Any cost claim should be shown on a distorted mesh too: scores and costs in F19-F33 are for the regular Kuhn mesh only.

Files: `src/freespace_{grad,newton,band,irregular,supercell,import,table}.py`; `results/freespace/best_*.json` (elements), `cert_*.json`, `fin.log`, `jit.log`, `irr2.log`, `cube.log`, `next.log`, `supercell.log` (in that last file the ML5n106 and ML5n129q-R lines at 0.22 are invalid: node-matching ties, fixed, reruns in `next.log`).

## F35. The cube eigenvalue test hides direction-dependent errors: for travelling waves on distorted meshes the new degree-4 element costs 0.3-0.5x ML4n88d-SR + A91, and ML5n102 costs 0.3-0.6x ML5n129q-R (numerical)

Follows F34, where degree-4 elements with a much better interior dispersion score showed no gain on distorted cubes.

**Why the two tests disagreed.** A Dirichlet cube mode (a, b, c) superposes the waves (+-a, +-b, +-c), so its eigenvalue error is close to the *signed mean* of the dispersion error over those directions (`src/freespace_cubepredict.py`, 8 modes, 3 blocks, 0.1 h). ML4n88d-SR + A91 has errors of opposite sign along the cube diagonals, and they cancel:

| Predicted max error, N = 5 | with cancellation | mean of absolute values | (2,2,2), four directions |
|---|---:|---:|---|
| ML4n88d-SR + A91 | 3.2e-8 | 4.6e-7 | +8.5e-7, -3.1e-7, -3.4e-7, -3.3e-7 |
| ML4n88n-D | 1.8e-8 | 3.0e-8 | -4.7e-8, -7e-9, -8e-9, -1.0e-8 |

This is a prediction from the interior alone. ML4n88n-D's measured cube error (8-12e-8 at N = 5) is above it, so the cube has a further contribution that was not identified. In the cube the cancellation is physical (parallel walls send a wave through all four directions); a wave crossing a mesh once does not get it.

**Distorted-mesh objective** (`src/freespace_distort.py`): lambda_max and rms |dispersion error| over random periodic blocks at 0.1, 0.15 and 0.2 h, with exact gradient and Hessian. "D0" = space only, 3 blocks; "D" = nodes and space, 6 blocks. On 6 unseen blocks the score falls from 114 / 123 (ML4n88d-SR + A91, kh 1.3 / 2) to 46 / 65 (ML4n88n, F34) and 32 / 34 (ML4n88n-D).

**Test without cancellation** (`src/freespace_wave.py`). One plane wave crosses a distorted periodic mesh; its error splits into
- a *field error*, constant in time, rate p + 1;
- a *drift* from dispersion, growing with distance, rate 2p. This is the only part that F19-F34 measured.

The closed form agrees with time stepping within 0.4%, and the operator with an independent assembly to 1e-10. At kh 2, 0.1 h distortion:

| Element | lambda_max | field error | drift (relative eigenvalue error) |
|---|---:|---:|---:|
| ML4n88d-SR + A91 | 3,499 | 1.8e-4 | 1.1e-7 |
| ML4n88n (F34) | 3,105 | 7.4e-5 | 3.2e-8 |
| ML4n88n-D | 3,130 | 7.0e-5 | 2.4e-8 |
| ML5n129q-R | 28,630 | 1.2e-5 | 3.1e-9 |
| ML5n107b | 12,109 | 2.5e-5 | 4.7e-9 |
| ML5n102-D0 | 2,365 | 2.5e-5 | 4.6e-8 |

The drift of ML4n88d-SR + A91 reaches its field error only after about 500 wavelengths. Below that distance the field error decides, and no element here was optimized for it.

**Cost at equal error by distance travelled** (`src/freespace_wavetable.py`, `wave_table_F35.json`; work per unit volume and time, arbitrary unit; 0.1 h; * = extrapolated in kh):

| Wavelengths, error | ML4n88d-SR + A91 | ML4n88n-D | ML5n102-D0 | ML5n106-D0 | ML5n107b | ML5n129q-R |
|---|---:|---:|---:|---:|---:|---:|
| 10, 1e-3 | 4.5e4 | 2.2e4* | **1.7e4*** | 2.1e4* | 4.2e4* | 5.9e4* |
| 10, 1e-4 | 2.8e5 | 1.3e5 | **7.6e4** | 9.4e4 | 1.9e5 | 2.6e5 |
| 10, 1e-5 | 1.8e6* | 7.2e5 | **3.6e5** | 4.5e5 | 8.9e5 | 1.2e6 |
| 100, 1e-3 | 4.8e4 | **2.4e4*** | 3.5e4* | 4.4e4* | 5.0e4* | 6.2e4* |
| 100, 1e-4 | 2.8e5 | 1.3e5 | **9.9e4** | 1.2e5 | 1.9e5 | 2.7e5 |
| 1000, 1e-3 | 1.1e5 | **4.7e4** | 8.8e4 | 1.1e5 | 1.2e5 | 1.4e5* |
| 1000, 1e-4 | 3.9e5 | **1.7e5** | 2.2e5 | 2.7e5 | 2.7e5 | 4.0e5 |
| 1000, 1e-5 | 1.8e6* | 7.7e5 | **5.9e5** | 7.1e5 | 9.3e5 | 1.4e6 |

At 0.2 h the cheapest element is the same except at 1000 wavelengths and 1e-4, where ML5n102-D0 is slightly cheaper than ML4n88n-D (3.8e5 against 4.2e5).

**With walls, and on another mesh layout** (`freespace_wave.py pulse`): a smooth pulse in the Dirichlet cube to time 2, against the exact sine sum. Relative L2 error, cost:

| Element | jittered Kuhn 0.1 h, N = 5 | N = 6 | body-centred 0.1 h, N = 5 | N = 6 |
|---|---|---|---|---|
| ML4n88d-SR + A91 | 1.9e-4, 1.74e9 | 7.6e-5, 3.54e9 | 3.8e-5, 6.81e9 | 1.5e-5, 1.39e10 |
| ML4n88n-D | 7.8e-5, 1.61e9 | 2.9e-5, 3.46e9 | 9.2e-6, 6.01e9 | 3.7e-6, 1.26e10 |
| ML5n102-D0 | 3.4e-5, 1.87e9 | 1.1e-5, 3.93e9 | 2.7e-6, 7.68e9 | 9.4e-7, 1.62e10 |
| ML5n129q-R | 1.6e-5, 1.05e10 | 5.3e-6, 2.23e10 | 1.7e-6, 4.00e10 | 5.7e-7, 8.18e10 |

At equal error (rate p + 1, N = 6) ML4n88n-D costs 0.45x (jittered) and 0.29x (body-centred) of ML4n88d-SR + A91, and ML5n102-D0 0.29x and 0.28x of ML5n129q-R. One mesh seed per family.

**Status.** ML4n88n-D and ML4n88h-D: node rules certified (`cert_*.json`; existence of an element). ML4n88{n,h}-D and ML5n{102,106,107b}-D0: float spaces, pass `freespace_verify.py` (all errors at most 1e-12). The two D runs had not converged (line search failing at |g| about 40-60). A91 elements optimized the same way (from ML4n88d-SR + A91) drifted off the accuracy condition by 4e-7 and were discarded; the baseline itself is clean (1.7e-15).

**Consequence.** This reverses F34's conclusion that ML4n88d-SR + A91 "survives as the robust choice": it leads only in the cube eigenvalue test. ML4n88n-D replaces it, and for field accuracy ML5n102 is the best degree-5 element. The degree-4/5 crossover depends on what is measured: 6e-10 to 8e-9 for cube eigenvalues, but for the field error of a travelling wave it is above 1e-3 at 10 wavelengths, between 1e-3 and 1e-4 at 100, and between 1e-4 and 1e-5 at 1000 (0.1 h). The paper's cost section must say which error it means.

Files: `src/freespace_{distort,wave,wavetable,cubepredict}.py`; `results/freespace/` (`best_*-D{,0}.json`, `cert_*-D.json`, `wave_*`, `distort_heldout_p{4,5}.log`, `cubepredict_F35.log`, `cube_distorted_F35.json`, `d0_*.log`, `d1_*.log`).

## F36. The smallest symmetric mass-lumped tetrahedra have 11, 24, 44 and 72 nodes at degrees 2-5 (proven)

F33 found a 44-node degree-4 and a 72-node degree-5 element and nothing smaller, but only by failed searches. This is now a theorem.

**Theorem.** Among all elements with S4-symmetric nodes, positive weights, C0 conformity, P_p in U and accuracy on U x P_{p-2} (C1-C4, no restriction on the space U), the minimum node counts are

| Degree | Minimum | Attained by | Published (Geevers et al. 2018) | Certificate for "none below" |
|---|---:|---|---:|---|
| 2 | **11** | V, Em, I1 | 15 | 1 pattern, 1 polynomial |
| 3 | **24** | V, Ep, F1, I4 | 32 | 2 patterns, 1 polynomial |
| 4 | **44** | V, Em, Ep, F3, I4, I6 | 60 | 11 patterns (4 maximal), 36 polynomials |
| 5 | **72** | V, 2 Ep, 2 F3, 2 I4, I12 | none | 98 patterns (28 maximal), 5,317 polynomials |

**Lower bound** (`src/minimal_prove.py`; conditions (1)-(4) in its docstring).
- The rule must be exact on P_{2p-2}, and P_p must be determined by the nodes on every closed vertex, edge, face and the cell. This leaves finitely many orbit patterns below a given node count. Conformity is only needed on faces: the function of a node off an edge vanishes on some face containing that edge, so edge traces depend on edge nodes only.
- For each pattern, a polynomial f of degree <= 2p-2 that is >= 0 at every admissible node position and has a negative mean rules out every rule with weights >= 0. The node positions (up to 8 parameters) are bisected until each box has its own f. An LP proposes f; its sign is proven by exact Bernstein coefficients.
- The proof also covers weights equal to zero and coinciding nodes.

**By hand at degrees 2 and 3.**
- Degree 2: below 11 nodes only V, Em is possible. f = 1 - 4 e2 is 1 and 0 there, and its mean is -1/5.
- Degree 3: below 24 nodes only V, Ep, F1 (and I1) is possible. f = (1 - 4 e2)^2 - 3 e3 - 16 e4 is 1 at V, a square on the edges, and 0 at F1 and I1; its mean is -1/30.

**Upper bound.** Rules certified by `certify_freespace.py` (Krawczyk radius 1e-40): `cert_ML4n44.json`, `cert_ML5n72.json` (F33) and `cert_ML2n11.json`, `cert_ML3n24.json` (new). Existence of a space on them is F33's existence theorem; F37 also constructs proven spaces explicitly. ML2n11 and ML3n24 were also built explicitly (`src/minimal_direct.py`, P_p plus interior bubbles): accuracy errors below 1e-15, conforming face traces, and the lowest cube eigenvalue converges at rates 3.7 (N = 4 to 6) and 6.1 (expected 4 and 6).

**Checks.** `src/minimal_check.py` shares no code with the prover: it enumerates the patterns again, replays every bisection tree, and re-verifies every polynomial by exact substitution and monomial-by-monomial integration (python-flint). All four certificates verify. Every damaged certificate it was given (missing pattern, missing leaf, negated, zeroed or lowered polynomial, raised claim, unsplit box) is rejected. Control: the patterns of ML4n44 and ML5n72 are not provable; the boxes shrink around the rules without closing.

**Limits.** Elements without S4 symmetry or with zero or negative weights are not covered. Minimal is not cheapest: ML5n72 scores about 3x worse than ML5n129q-R (F33); ML2n11 and ML3n24 were not optimized or scored. No literature check was made for the 11- and 24-node elements beyond the sources already cited here; the smallest published degree-2 element there has 14 nodes (Mulder 2026). Degree 6 was not attempted: no element below 238 nodes is known, and F33's failed search reached 150.

**Independent confirmation.** GitHub issue 5 (@JfowlerSIAI) reports elements with 11, 24, 44 and 72 nodes and the same orbit patterns, with hand proofs of minimality at degrees 2 and 3. It was written without access to F33–F37, which were not yet published. The minimality of 44 and 72, left open there, is proven above.

Files: `src/minimal_{prove,check,direct}.py`; `results/minimal/` (`below_p*_n*.json` certificates, `check_p*.log`, `cert_ML2n11.json`, `cert_ML3n24.json`, `direct.log`).

## F37. The optimized free spaces of F33-F35 are proven, and the minimal elements have explicit proven spaces

F33-F35 certified only the nodes and weights of the new elements; their optimized spaces were float. Now all 15 stored elements (ML4n62, 77, 88{g,h,n}, 88{h,n}-D; ML5n102, 106, 107, 107{a,b}, 102-D0, 106-D0, 107b-D0) are proven: an exact space satisfying C1-C3 lies next to each stored one.

**Method** (`src/certify_phi.py`, arb balls over the true nodes and weights). Conformity is a zero pattern: the function of node x contains only monomials whose support includes that of x. The other conditions are treated on vertices, edges, faces and the cell in turn. On each, the unknown coefficient block Phi has a left condition V^T Phi = M (P_p is reproduced) and a right condition Phi R = T (nodal values; in the cell also the moments against P_{p-2}). They are compatible, V^T T = M R, exactly because the rule is exact on P_{2p-2}. Then

    Phi_1 = Phi_f + V (V^T V)^-1 (M - V^T Phi_f),   Phi* = Phi_1 + (T - Phi_1 R) (R^T R)^-1 R^T

satisfies both. Only the two Gram matrices must be invertible, which the interval solves prove. Averaging over S4 makes Phi* equivariant. No bookkeeping of dependent equations is needed (unlike `certify_space.py`, F29), and each element takes about a second.

**Result** (`results/freespace/certspace_*.json`, with the SHA-256 of the element file, line endings normalized to LF). The nodal functions of the proven space differ from the stored ones by at most 1.5e-9 anywhere on the tetrahedron (coefficients up to 1e7), the nodes by at most 5e-13. As a guard against programming errors, all conditions are evaluated again on the final balls: every residual is below 2e-25.

**Minimal elements.** The formula also works from Phi_f = 0, so it gives explicit proven spaces on the minimal rules: `results/minimal/space_{ML2n11,ML3n24,ML4n44,ML5n72}.json` (degrees 6, 8, 9, 11). The upper bounds of F36 therefore no longer rest on F33's general existence theorem.

**Checks** (`src/certify_phi_test.py`). Separate float code confirms the four explicit spaces (all errors at most 1e-15). A weight or node off by 1e-12, an unproven rule, and a degree-4 rule used at degree 5 are not proven. A basis function damaged by 1% is repaired, with a large reported shift.

**What this does not cover.** lambda_max, dispersion scores and costs remain numerical. The elements use exact stiffness, so no stiffness rule needs a proof; the exception is ML4n77 with A91. There A91 (proven in F30) has the degree C8 needs (3 + 8 = 11), but C7 was not certified. ML4n88n and ML4n88n-D have the same nodes as ML4n88g: the "D" run of F35 changed only the space of ML4n88n.

ML5n106-D0 had no node certificate (its nodes differ from ML5n106 by up to 4e-3); it now has one (`cert_ML5n106-D0.json`).

Files: `src/certify_phi{,_test}.py`; `results/freespace/certspace_*.json`, `certspace.log`; `results/minimal/space_*.{json,log}`, `certify_phi_test.log`.

## F38. At degrees 4 to 8 some interior bubble must have degree at least p + 3 (proven)

Contributed by @JfowlerSIAI (GitHub issue 6). I checked the proof step by step and wrote a separate implementation of its exact computations.

**Theorem.** Let 4 ≤ p ≤ 8. Every S4-symmetric element of degree p that satisfies C1–C3 (weights of any sign) has a function in U that vanishes on ∂T and has degree at least p + 3. In Mulder's family (p ≤ p1 ≤ p2 ≤ p3) this means p3 ≥ p + 3.

The bound is attained at p = 4 (ML4n72, p3 = 7) and p = 5 (ML5n123, p3 = 8).

**What it settles.** These spaces have no element at all. Before, they were only "fewer unknowns than equations" or "no solution found":
- degree 4: U(4,4,5,5), U(4,4,5,6), U(4,4,6,6), U(4,5,5,5), U(4,5,5,6), U(4,5,6,6), U(4,6,6,6);
- degree 5: U(5,5,6,7), U(5,5,7,7), U(5,6,6,7), U(5,6,7,7), U(5,7,7,7);
- degree 6: every U(6,p1,p2,p3) with p3 ≤ 8.

Of the eight spaces without solutions in F3's block table, six are now excluded. U(5,6,6,8) and U(6,7,8,10) are not.

**Proof.** Let b = x0x1x2x3 and k = p − 2. Suppose every function of U that vanishes on ∂T is b·g with deg g ≤ k. Let G be the space of these g and X the set of interior nodes.
1. By C1 and C2, evaluation is an isomorphism G → R^X. By C3, Σ_X w b g q = ∫ b g q for g ∈ G, q ∈ P_k. With g the nodal function of a node x and q = g this gives w(x) b(x) = ∫ b g² > 0.
2. If q ∈ P_k is orthogonal to G in L²(b), then step 1 gives q = 0 on X. So on X the reproducing kernel K of P_k in L²(b) equals that of G, and the latter is diagonal on X. Hence K(x, y) = 0 for all x ≠ y in X.
3. If q ∈ P_{k−1} vanishes on X, then ∫ b q² = 0, because b q² ∈ P_{2p−2}. So P_{k−1} ⊂ R^X ≅ G ⊂ P_k as S4 representations. For k = 3 to 6 this forces an I6 or an I12 orbit. For k = 2 it leaves I4, 2 I4, I6, I4 + I6, C + I4 and C + I6.
4. On an I6 or an I12 orbit the kernel conditions have no common solution, even over ℂ. For k = 2 the sets without I6 are excluded the same way; for a single I4 orbit, exactness on b·P_2 forces (1/6, 1/6, 1/6, 1/2), where K ≠ 0. ∎

**Check** (`src/bubble_degree.py`, python-flint, about 1 s). It enumerates every orbit set allowed by the characters (6, 8, 31, 27 and 182 sets for p = 4 to 8) and excludes each one by exact rank computations. Positive control: at p = 3 the theorem fails, since ML3n32 has bubbles of degree p + 2 only. There the kernel is diagonal on its I4 orbit, as step 2 requires, and gives back the weight 9/70.

**Related observation.** For p = 5 and p3 = 8 the interior block is a square system of 11 equations (F3). ML5n115, both ML5n123, ML5n129 and ML5n129q have the same interior nodes and weights in all 48 digits compared. Annealing within these spaces moves only the boundary nodes, so the interior block can be solved once.

**Limits.** Nothing for p ≥ 9, and nothing against p3 = p + 3 at p = 6, where the interior block is two unknowns short.

Files: `src/bubble_degree.py`, `results/bubble_degree.log`.

## F39. Every recorded element re-verified by two independent methods (verified)

Standing assignment #1 ("vet the code for errors ... read it as an independent reviewer") left the degree-5/6 elements unchecked. I re-validated all 17 recorded elements (6 degree-4, 6 degree-5, 5 degree-6) with two independent guards that reuse none of the repo's own result files and little of its code:

- **`src/certificate_recheck.py`** re-runs the repo's own rigorous proofs from each stored high-precision point: `certify.py` (Krawczyk existence: box strictly inside, positive weights/coordinates) and `certify_uni.py` (unisolvence of U and the face trace). It asserts each passes and, where a recorded `*-certificate.json` exists, that the fresh run agrees.
- **`src/quadrature_exactness.py`** is independent in a stronger sense: it does not run certify at all. It rebuilds the node/weight set from the stored parameters (read as exact 50-digit Fractions) and checks the defining property of a mass-lumped element directly — that the rule integrates U and U·P_{p-2} exactly against `simplex_integral`. A genuine element is exact to input precision.

**Results.** All 17 elements pass both checks:

- Exactness (`quadrature_exactness.py`): every element integrates U and U·P_{p-2} to input precision — residuals 1e-54 to 1e-72 across degree 4, 5 and 6. **All PASS.** A sensitivity gate confirms the check is not vacuous: perturbing one ML4n72 weight by 1e-9 is flagged as non-exact (guarded by `src/quadrature_exactness_test.py`).
- Certificates (`certificate_recheck.py`): all 17 elements PASS existence, positive coordinates, and unisolvence of U and the face trace, and every one matches its recorded certificate. Degree-6 unisolvence (exact rational interval arithmetic on a 272-311 row Vandermonde, a few minutes per element) completes cleanly.

Exact quadrature to input precision corroborates unisolvence but does not prove it (a function u ∈ U vanishing at all nodes need not have u² in the exactly-integrated space), so the two checks are genuinely independent: `certify_uni.py` proves the Vandermonde nonsingular, while `quadrature_exactness.py` proves the rule integrates U and U·P_{p-2}. Both pass for all 17.

**mlsearch false-negative (issue #15).** While validating I found that `mlsearch.Problem.valid()` rejects a valid element whenever an orbit lands in a non-canonical parameter half (e.g. an edge orbit with `t > 0.5`, which is the *same* element as `t < 0.5`). The certified ML5n115 point has `residual²=8.8e-31, valid=True`; flipping one edge parameter `t→1−t` gives `residual²=1.0e-30` (identical node set) but `valid=False, reason=position`. Over 30 seeds × 200 starts only 13% recover the valid element. Impact is bounded because `PLAN.md` already forbids claiming nonexistence from random starts, but "no solution found" for a square system is weaker than the residual suggests. Filed as [issue #15](https://github.com/bitflora/quadrature-tetrahedra/issues/15).

Files: `src/certificate_recheck.py`, `src/quadrature_exactness.py`, `src/quadrature_exactness_test.py`.

## Open

- F20 (issue 15): anneal U(4,5,6,7) #970 with a stiffness rule in the loop, and score the 737 hidden solutions of the other spaces.

- F36: degree 6 minimality or a smaller degree-6 element (the same test can rule out patterns before searching them); space optimization of ML2n11 and ML3n24. (Space certificates for F33-F35: done in F37.)

- F35: optimize for the field error (rate p + 1), which decides below several hundred wavelengths and has not been an objective so far; ML5n102's pattern is the natural start. Also: why the cube error of ML4n88n-D exceeds the interior prediction, more mesh seeds, and ML4n60 in the travelling-wave test for the paper's baseline.

- F34 (distorted-mesh objective: done in F35). Not tried: a converged ML4n88n, stiffness rules at degree 5, a pattern screen with the Newton solver, degree 6.

- F33 (partly done in F34): still not tried: richer degree-5 faces above 111 nodes and a stronger degree-6 search (edge enrichment, over 150 nodes). F33 supersedes the "best pair" statements below for degree 5.

- F29/F30: ML4n88d-SR + A91 (degree 4, cheapest to 1.6–1.8e-9) and ML5n129q-R (degree 5, below) are the current best pair. Both are fully proven: the spaces (F29), A91, and C6–C8 for ML4n88d-SR + A91 (F30). The costs are numerical. ML5n129q-R's objective was still falling (about 0.5% per 20 generations) at generation 300, and it stops at kh 2. Widening it to kh 3 does not pay (F31): the space falls back to ML5n129q-S's constants. The MPC203 degree-13 family (23 parameters) has not been searched. A rate-objective space for ML5n156a (no node certificate) or ML5n129q at kmax 5 (now seedable) has not been tried.
- F22/F23/F28/F29: the degree-4/5 crossover is pinned at 1.6–1.8e-9 (F29/F30, ML5n129q-R; degree 4 measured to 2.3e-11 in F28).
- F32: degree 6 (ML6n272-K + CH248, measured to 1e-11 with refined meshes) stays 2.7–3.5× costlier than ML5n129q-R; the degree-5/6 crossover extrapolates to about 1e-17. Not tried: a score pass on ML6n272-K (pass 1 left its constant unchanged), ML6n272 at kmax 9 (now possible after the F32 fix), certifying the degree-6 spaces, and a faster dd Lagrange solve (iterative refinement instead of 40-digit Gauss–Jordan) that would make the rate objective usable inside spaceopt at degree 6.
- F21/F27: no symmetric stiffness rule smaller than CH209/q208/q244 is known or excluded. Double-precision homotopy (F27) reaches no further than LM. At random starts the C8 Jacobian condition is 1e11–1e19 at degree 15, so a search would need multiprecision path tracking (at least quad-double) or a structured start system. N = 5 settled the ML6n298/ML6n272 ranking: ML6n298 + CH209 stays cheapest to at least 1e-10.
