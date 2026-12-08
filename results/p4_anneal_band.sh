#!/bin/sh
# F22: anneal U(4,5,6,7) with CH59 in the loop on the band objective: worst (or q-mean) ratio of the guarded
# score at kh = 1.25, 1.5, 2, 2.5, 3 to the best known degree-4 score there (ML4n88c at kh <= 2, ML4n88b above).
cd "$(dirname "$0")/../src"
R=../results/stiffness/atlas/CA-T3-09-59-PI-CH.json
REFS=1.567,3.249,16.41,45.47,94.68
run() { python p6_anneal.py ../results/p4_maxmin_4567.json $1 ../results/p4_band_$2.json --rule $R \
  --objective band --kref 1.25,1.5,2,2.5,3 --refs $REFS --bandq $3 --walkers 4 --workers 4 --steps 2000 \
  --floor 5e-4 > ../results/p4_band_$2.log 2>&1; }
run ../results/p4_scoreq15_4567_616.json c inf &
run ../results/p4_scoreq_4567_798s.json b inf &
run ../results/scratch/z_4567_616.json 0 inf &
run ../results/p4_scoreq15_4567_616.json c_q8 8 &
wait
