#!/bin/sh
# F29: mesh test of the degree-5 space from the dd rate objective (spaceopt.py --objective rate, exact stiffness,
# ML5n129q kmax 6 face moves, generation 100), as F25: Lanczos at N = 3-5, refined mesh_hp.py at N = 6-9.
cd "$(dirname "$0")/../src"
E=../results/elements/ML5n129q.json
S=../results/${SPACE:-spaceopt_rate_n129q_k6_g100}.json
TAG=${TAG:-ML5n129qR_g100}
O=../results
T=$O/mesh_F29.times
thr() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
lo() { thr 2; echo "start N345 $(date)" >> $T
  python cost_compare.py $E --N 3,4,5 --space $S --solver lanczos --out $O/cost_${TAG}_N345.json > $O/cost_${TAG}_N345.log 2>&1
  echo "done N345 rc=$? $(date)" >> $T; }
hp() { thr $2; echo "start N$1 $(date)" >> $T
  python mesh_hp.py $E --N $1 --space $S --out $O/meshhp_${TAG}_N$1.json > $O/meshhp_${TAG}_N$1.log 2>&1
  echo "done N$1 rc=$? $(date)" >> $T; }
lo & hp 6 2 & hp 7 2 & hp 8 2 & hp 9 3 &
wait
