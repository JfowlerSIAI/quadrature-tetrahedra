#!/bin/sh
# F22/F23 open item: refined (double-double Rayleigh-Ritz) mesh errors for ML4n88d-SR (ML4n88d-S space
# re-optimized with A91, used with A91) at N = 10-16, to pin the degree-4/5 crossover below 3e-10.
cd "$(dirname "$0")/../src"
E=../results/elements/ML4n88d.json
S=../results/spaceopt_rule_n88d_k5_a91_S.json
A=../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json
O=../results
T=$O/meshhp_F28.times
run() {  # run N THREADS
  N=$1; export OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=$2 MKL_NUM_THREADS=$2
  echo "start N$N $(date)" >> $T
  python mesh_hp.py $E --N $N --space $S --rule $A --out $O/meshhp_ML4n88dSR_a91_N$N.json > $O/meshhp_ML4n88dSR_a91_N$N.log 2>&1
  echo "done N$N rc=$? $(date)" >> $T
}
run 10 2 & run 12 4 & run 14 6 & run 16 8 &
wait
