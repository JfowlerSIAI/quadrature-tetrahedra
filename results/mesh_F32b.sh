#!/bin/sh
# F32: mesh test of ML6n272's face-move space (kmax 8, CH248 in the loop, lambda_max pass end point), Lanczos, 11 modes.
cd "$(dirname "$0")/../src"
E=../results/elements/ML6n272.json
S=../results/spaceopt_bloch_n272_k8_face_ch248_last.json
Q=../results/stiffness/atlas/CA-T3-16-248-PI-CH.json
O=../results
T=$O/mesh_F32.times
thr() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
run() { thr $2; echo "start 272 N$1 $(date)" >> $T
  python cost_compare.py $E --N $1 --space $S --rule $Q --solver lanczos --out $O/cost_ML6n272K8_ch248_N$1.json > $O/cost_ML6n272K8_ch248_N$1.log 2>&1
  echo "done 272 N$1 rc=$? $(date)" >> $T; }
run 3 2 & run 4 4 & run 5 6 &
wait
