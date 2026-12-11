#!/bin/sh
# F23: mesh test of ML5n129q + q122 (rate-objective rule) at N = 5-10, plain Lanczos, 11 Dirichlet modes.
cd "$(dirname "$0")/../src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
R=../results/stiffness/ML5n129q-stiffness-q122.json
for N in 5 6 7 8 9 10; do
  python cost_compare.py ../results/elements/ML5n129q.json --solver lanczos --rule $R --N $N \
      --out ../results/cost_ML5n129q_q122_N$N.json > ../results/cost_ML5n129q_q122_N$N.log 2>&1 &
done
wait
