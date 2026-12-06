#!/bin/sh
# Anneal on the dispersion score with the Chuluunbaatar 59-point degree-9 stiffness rule in the loop, 3 workers.
cd "$(dirname "$0")/../src"
R=../results/stiffness/atlas/CA-T3-09-59-PI-CH.json
run() { python p6_anneal.py ../results/p4_maxmin_$1.json $2 ../results/p4_scoreq_$1_$3.json --rule $R \
  --objective score --kref 2,3 --walkers 3 --workers 3 --steps 1500 --floor 5e-4 > ../results/p4_scoreq_$1_$3.log 2>&1; }
run 4567 ../results/scratch/z_4567_616.json 616
run 4667 ../results/p4_bloch_4667_135.json 135
run 4567 ../results/p4_score_4567_798.json 798s
run 4667 ../results/p4_score_4667_1500.json 1500s
