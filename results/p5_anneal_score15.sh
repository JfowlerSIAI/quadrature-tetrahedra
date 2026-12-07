#!/bin/sh
# Degree-5: anneal ML5n129 and sweep #456 on kh = 1.25, 1.5 with the A91 rule in the loop (tunes for errors
# ~1e-8..1e-9, as ML4n88c did at degree 4). Float e(kh=1.25) ~ 3.5e-10 has ~5% noise.
cd "$(dirname "$0")/../src"
R=../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json
run() { python p6_anneal.py ../results/$1.json $2 ../results/p5_scoreq15_$3.json --rule $R \
  --objective score --kref 1.25,1.5 --walkers 4 --workers 4 --steps 1500 --floor 5e-4 > ../results/p5_scoreq15_$3.log 2>&1; }
run p5_maxmin_5678 ../results/p5_bloch_5678_107.json 129 &
run p5_sweep_5678 ../results/scratch/z_5678s_456.json s456 &
wait
