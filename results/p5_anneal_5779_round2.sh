#!/bin/sh
# U(5,7,7,9) #64: continue from the score anneal (not converged: walkers 697-729). One run on Bloch lambda_max
# alone (the error constant is 7-20x below ML5n129, so there is room), one longer score run. Exact stiffness.
cd "$(dirname "$0")/../src"
Z=../results/p5_score_5779_64_11403.json
python p6_anneal.py ../results/p5_sweep_5779.json $Z ../results/p5_bloch_5779_64b.json \
  --objective bloch --walkers 5 --workers 5 --steps 3000 --floor 5e-4 > ../results/p5_bloch_5779_64b.log 2>&1 &
python p6_anneal.py ../results/p5_sweep_5779.json $Z ../results/p5_score_5779_64b.json \
  --objective score --kref 2,3 --walkers 5 --workers 5 --steps 3000 --floor 5e-4 > ../results/p5_score_5779_64b.log 2>&1 &
wait
