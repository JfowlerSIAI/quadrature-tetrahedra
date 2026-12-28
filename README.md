# Mass-lumped tetrahedral elements

Started 2026-12-02. The goal is to search for continuous mass-lumped finite elements on the tetrahedron, mainly degree 5. The highest degree published so far is 4: Geevers, Mulder and van der Vegt 2018, with 60, 61 and 65 nodes. The search must be exhaustive within a stated family of elements, and every result must be verifiable.

This project came out of a prior-art review of quadrature rules with few points in `../research/minimal-quadrature/README.md`. That review found that point-count records for plain quadrature on triangles and tetrahedra are already handled by the Cubature Atlas, so this narrower target was chosen instead.

- [BACKGROUND.md](BACKGROUND.md): the problem, prior art, sources and open checks.
- [PLAN.md](PLAN.md): method, validation targets, stages and stop rules.
- [FINDINGS.md](FINDINGS.md): results, each with a confidence label.
- `src/`: the solver, Python plus numpy, with exact rational linear algebra where it matters. If numba and scipy are installed, `src/mlfast.py` compiles the Levenberg–Marquardt inner loop (about 8–11× faster); without them the search falls back to the pure-Python path. Independent re-verification of every recorded element (standing assignment #1) lives in `src/certificate_recheck.py` (re-runs the Krawczyk existence and unisolvence certificates) and `src/quadrature_exactness.py` (checks U and U·P_{p-2} exactness directly, with a guarding test in `src/quadrature_exactness_test.py`).
- `results/`: run logs and found elements as JSON.

## Run

```powershell
python src/mlsearch.py --help
```
