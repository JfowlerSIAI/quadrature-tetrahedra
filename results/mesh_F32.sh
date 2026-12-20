#!/bin/sh
# F32: mesh test of the degree-6 face-move space (ML6n298 kmax 8, CH248 in the loop, score pass generation 100)
# against ML6n298 + CH209 (F21). Lanczos, 11 Dirichlet modes.
cd "$(dirname "$0")/../src"
E=../results/elements/ML6n298.json
S=../results/spaceopt_score_n298_k8_face_ch248_g100.json
Q=../results/stiffness/atlas/CA-T3-16-248-PI-CH.json
O=../results
T=$O/mesh_F32.times
thr() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
run() { thr $2; echo "start N$1 $(date)" >> $T
  python cost_compare.py $E --N $1 --space $S --rule $Q --solver lanczos --out $O/cost_ML6n298K8_ch248_N$1.json > $O/cost_ML6n298K8_ch248_N$1.log 2>&1
  echo "done N$1 rc=$? $(date)" >> $T; }
run 3 2 & run 4 4 & run 5 6 & run 6 8 &
wait
