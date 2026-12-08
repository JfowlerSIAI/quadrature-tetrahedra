#!/bin/sh
# F22: degree-4/5 crossover meshes. ML4n88c + CH59 at N = 9-12, ML5n129q + A91 at N = 7-8 (plain Lanczos).
cd "$(dirname "$0")/../src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
CH=../results/stiffness/atlas/CA-T3-09-59-PI-CH.json
A91=../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json
run() { echo "start $(date)" >> ../results/crossover_F22.times; python cost_compare.py ../results/elements/$1.json --solver lanczos --rule $2 --N $3 \
  --out ../results/cost_$1_$4.json > ../results/cost_$1_$4.log 2>&1; echo "done $1 $4 $(date)" >> ../results/crossover_F22.times; }
run ML5n129q $A91 7 A91_N7 &
run ML5n129q $A91 8 A91_N8 &
run ML4n88c $CH 9,10 CH59_N910 &
run ML4n88c $CH 11 CH59_N11 &
wait
run ML4n88c $CH 12 CH59_N12
