#!/bin/sh
# F18 follow-up: anneal ML4n88/ML4n94 starts on the dispersion score (kh in {2,3}), 4 workers.
cd "$(dirname "$0")/../src"
run() { python p6_anneal.py ../results/p4_maxmin_$1.json $2 ../results/p4_score_$1_$3.json \
  --objective score --kref 2,3 --walkers 4 --workers 4 --steps 1500 --floor 5e-4 > ../results/p4_score_$1_$3.log 2>&1; }
run 4567 ../results/scratch/z_4567_616.json 616
run 4667 ../results/p4_bloch_4667_135.json 135
run 4567 ../results/scratch/z_4567_779.json 779
run 4667 ../results/scratch/z_4667_1500.json 1500
run 4667 ../results/scratch/z_4667_718.json 718
run 4567 ../results/scratch/z_4567_798.json 798
