#!/bin/sh
# F32: refined (dd Rayleigh-Ritz) meshes for ML6n272 + face-move space (kmax 8) + CH248 at N = 6, 7.
cd "$(dirname "$0")/../src"
E=../results/elements/ML6n272.json
S=../results/spaceopt_bloch_n272_k8_face_ch248_last.json
Q=../results/stiffness/atlas/CA-T3-16-248-PI-CH.json
O=../results
T=$O/meshhp_F32.times
thr() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
hp() { thr $2; echo "start N$1 $(date)" >> $T
  python mesh_hp.py $E --N $1 --space $S --rule $Q --out $O/meshhp_ML6n272K8_ch248_N$1.json > $O/meshhp_ML6n272K8_ch248_N$1.log 2>&1
  echo "done N$1 rc=$? $(date)" >> $T; }
hp 6 8 & hp 7 12 &
wait
