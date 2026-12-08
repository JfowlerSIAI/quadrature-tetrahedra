#!/bin/sh
# F22: extend the crossover: ML5n129q + A91 at N = 9, ML4n88 + CH59 at N = 11-12.
cd "$(dirname "$0")/../src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CH=../results/stiffness/atlas/CA-T3-09-59-PI-CH.json
A91=../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json
python cost_compare.py ../results/elements/ML5n129q.json --solver lanczos --rule $A91 --N 9 --out ../results/cost_ML5n129q_A91_N9.json > ../results/cost_ML5n129q_A91_N9.log 2>&1 &
python cost_compare.py ../results/elements/ML4n88.json --solver lanczos --rule $CH --N 11 --out ../results/cost_ML4n88_CH59_N11.json > ../results/cost_ML4n88_CH59_N11.log 2>&1
wait
python cost_compare.py ../results/elements/ML4n88.json --solver lanczos --rule $CH --N 12 --out ../results/cost_ML4n88_CH59_N12.json > ../results/cost_ML4n88_CH59_N12.log 2>&1
