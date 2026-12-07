#!/bin/sh
# Degree-5 follow-up: anneal U(5,6,7,8) starts on the dispersion score with the Cubature Atlas 91-point
# degree-11 rule in the loop. kref 1.5,2: the float stiffness matches the 40-digit e(kh) to <1% there,
# while e(kh=1) ~ 3e-11 is off by 50%. Four starts in parallel, 3 walkers each.
cd "$(dirname "$0")/../src"
R=../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json
run() { python p6_anneal.py ../results/$1.json $2 ../results/p5_scoreq_$3.json --rule $R \
  --objective score --kref 1.5,2 --walkers 3 --workers 3 --steps 1500 --floor 5e-4 > ../results/p5_scoreq_$3.log 2>&1; }
run p5_maxmin_5678 ../results/p5_bloch_5678_107.json 129 &
run p5_sweep_5678 ../results/scratch/z_5678s_26.json s26 &
sleep 240   # let the first sweep_5678 job write its rule-stiffness pickle
run p5_sweep_5678 ../results/scratch/z_5678s_456.json s456 &
run p5_sweep_5678 ../results/scratch/z_5678s_278.json s278 &
wait
