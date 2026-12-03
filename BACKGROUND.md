# Background

## Problem

Explicit time stepping for the wave equation needs a diagonal mass matrix. A continuous mass-lumped element puts its quadrature points at the element's nodes. The lumped mass matrix is then diagonal, and its entries are the quadrature weights.

On simplices, plain P_p Lagrange elements do not lump accurately for p ≥ 2. The space is therefore enriched with face and interior bubbles. Mulder's notation (arXiv 2607.04995):

U(p0, …, pd) = span ∪_m S[V_m],  V_m = {η_m} ⊗ P_{p_m − m − 1},  η_m = x_0 x_1 ⋯ x_m (barycentric),

where S is symmetrization over the simplex group. Here p0 = p1 = p is the element degree, p2 is the degree of the face bubbles and p3 the degree of the interior bubbles. Examples:

| Element | Space | Nodes |
|---|---|---|
| Triangle, degree 2 | P2 + cubic bubble | 7 |
| Tetrahedron ML2n15 | U(2,2,3,4) | 15 |
| Tetrahedron ML3n32 | 4 vertices, 12 edge, 12 face and 4 interior nodes | 32 |

Requirements for an element of degree p:

1. **Unisolvent symmetric node set.** The number of nodes equals dim U, and the nodes form orbits of the simplex symmetry group.
2. **Conformity.** The face trace of U is the same on every face and is unisolvent on that face's nodes. Face nodes do not have to form a mass-lumped triangle element; their positions are free unknowns.
3. **Accuracy.** Geevers 2018 introduced a less restrictive criterion: the rule must be exact on U ⊗ P_{p−2}, that is, for every product u·q with u ∈ U and q ∈ P_{p−2}. The older criterion asked for exactness on P_{p+p'−2}, where p' is the highest degree in U.
4. **Positive weights,** with every node inside its own sub-simplex (vertex, edge, face or interior).
5. **Selection among solutions:** prefer a larger CFL estimate (a smaller largest eigenvalue of M⁻¹K) and fewer nodes.

## Prior art

| Source | What it does |
|---|---|
| Cohen, Joly, Tordjman 1993/95/2001; Chin-Joe-Kong, Mulder, van Veldhuizen 1999 (J. Eng. Math. 35) | Triangles of degree 2–5; tetrahedra with 23 nodes (degree 2) and 50 (degree 3) |
| Mulder 2013 (PIER 141) | Triangles of degree 6 |
| Cui, Leng, Lin, Ma, Zhang 2017 (NM-TMA 10(2) 331–350) | A search program (`quadrule`, public) for triangles and tetrahedra; new triangles of degree 7–9 under the old criterion. Tetrahedra only up to degree 3 (4, 23, 50 nodes), all previously known; no degree 5. Conjecture 3.1: only the orbit pattern of the regular uniform grid can be unisolvent. Allows vertex degree ≠ edge degree (their degree-9 triangle has degree 10 on edges). Suggests asymmetric interior nodes as a way to fewer nodes. |
| Geevers, Mulder, van der Vegt 2018 (SISC 40(5) A2830–A2857, arXiv:1803.10065) | New criterion. Tetrahedra ML2n15, ML3n32, ML4n60, ML4n61, ML4n65; degree 4 is the highest. They chose spaces and node configurations "by trying" and say they have no systematic way. Degree 5 is never mentioned. |
| Geevers, Mulder, van der Vegt 2019 (SISC 41(2), arXiv:1905.10104) | Quadrature rules for the stiffness matrices of these elements |
| Mulder 2022 (J. Sci. Comput. 92:38); Mulder 2024 (Geophys. Prosp. 72(3)) | New triangles of degree 5–7 under the new criterion. Degree-5 example: 30 nodes, 13 equations, 14 unknowns, so a one-parameter family. |
| Mulder 2023 (J. Sci. Comput. 95:45) | Proves Cui's Conjecture 3.1 for U(p1,…,pd) with non-decreasing degrees. Thm 1: the Vandermonde is block triangular by sub-simplex, so unisolvence holds iff each face/interior block is unisolvent. Lists tetrahedra only up to degree 4; no degree 5. Excludes spaces with only a subset of the higher-degree bubbles. |
| Marchildon & Zingg 2022 (J. Sci. Comput. 92) | Unisolvency of symmetric nodal distributions, triangles to degree 10 and tetrahedra to degree 7 (cited by Mulder 2023; not read) |
| Xie & Tang 2024 (arXiv:2405.13430) | Group-representation conditions for unisolvence in any dimension |
| Mulder 2026 (arXiv:2607.04995, submitted to JCAM) | A 14-node degree-2 tetrahedron (smaller CFL than ML2n15); 4D elements; mass and stiffness rules. Some systems were "too difficult to solve"; smaller rules "cannot be excluded". Solved in Mathematica. |
| Firedrake (KMV elements) | Supports degree ≤ 5 on triangles and ≤ 3 on tetrahedra |
| Wess, Kapidani, Codecasa, Schöberl (arXiv:2312.14716, JCP 2024; arXiv:2604.13921, 2026) | Competing method: dual cell, block-diagonal mass at any order, 3D Maxwell |

Checked 2026-12-02 and found nothing on degree-5 mass-lumped tetrahedra:

- all 36 Semantic Scholar citations of Geevers 2018 and all 19 of Cui 2017
- Cui et al. 2017 and Mulder 2023 in full (`research/`, read 2026-12-02): neither has a degree-5 tetrahedron. Mulder 2023's introduction surveys all known elements. It cites Cui et al. 2017 only for triangles of degrees 7–9, and lists 3D elements of degree 2, 3 and 4 only, the last from Geevers 2018.
- a targeted web search
- the Cubature Atlas repository (github.com/jukzi/cubature_atlas), which has no mass-lumping work.

Not yet read in full:

- Geevers' 2018 PhD thesis (not found)
- Marchildon & Zingg 2022 (unisolvence only; not expected to contain elements)

Read the thesis before claiming novelty.

## Data from Geevers 2018 (for validation)

| Element | Orbits, with multiplicities |
|---|---|
| ML2n15 | 4 + 6 + 4 + 1 (vertices, edge midpoints, face centres, centroid); weights 17/5040, 2/315, 9/560, 16/315 (volume 1/6) |
| ML3n32 | 4 + 12 + 12 + 4: (0,0,0), (a,0,0), (b,b,0), (c,c,c); 7 equations, 7 unknowns |
| ML4n60 | 8 classes: 4, 12, 6, 12, 12, 4, 6, 4 |
| ML4n61 | ML4n60 plus the centroid |
| ML4n65 | 10 classes: 4, 12, 6, 12, 12, 4, 4, 6, 4, 1 |

Dablain time-step constants c_K = 4, 12, 7.57 and 21.48 for K = 1–4. Elements per wavelength at dispersion error 0.001: ML2n15 6.6, ML3n32 3.2, degree 4 about 2.3.

## Sources

- Geevers, Mulder, van der Vegt 2018: https://arxiv.org/abs/1803.10065
- Geevers, Mulder, van der Vegt 2019: https://arxiv.org/abs/1905.10104
- Mulder 2026: https://arxiv.org/abs/2607.04995
- Cui et al. 2017: https://www.cambridge.org/core/journals/numerical-mathematics-theory-methods-and-applications/article/high-order-masslumping-finite-elements-on-simplexes/8CA5A90CEF70BDE4D5A35C988079B527
- Mulder 2023: https://link.springer.com/article/10.1007/s10915-023-02161-1
- Marchildon & Zingg 2022: https://doi.org/10.1007/s10915-022-01904-w
- Xie & Tang 2024: https://arxiv.org/abs/2405.13430
- Mulder 2022: https://link.springer.com/article/10.1007/s10915-022-01890-z
- Mulder 2024: https://onlinelibrary.wiley.com/doi/10.1111/1365-2478.13383
- Wess et al.: https://arxiv.org/abs/2312.14716, https://arxiv.org/abs/2604.13921
- Firedrake demo: https://www.firedrakeproject.org/demos/higher_order_mass_lumping.py.html
