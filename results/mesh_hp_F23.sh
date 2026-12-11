#!/bin/sh
# F23: refined (double-double Rayleigh-Ritz) mesh errors at N = 8-10, below the eps*lambda_max Lanczos floor.
cd "$(dirname "$0")/../src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
E=../results/elements/ML5n129q.json
O=../results/stiffness/rate
run() {  # run TAG N [--rule R]
  tag=$1; N=$2; shift 2
  python mesh_hp.py $E --N $N "$@" --out $O/meshhp_${tag}_N$N.json > $O/meshhp_${tag}_N$N.log 2>&1
}
Q=../results/stiffness/ML5n129q-stiffness-q122.json
A=../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json
run q122 8 --rule $Q & run q122 9 --rule $Q & run q122 10 --rule $Q &
run A91 8 --rule $A & run A91 9 --rule $A &
run exact 8 & run exact 9 &
wait
