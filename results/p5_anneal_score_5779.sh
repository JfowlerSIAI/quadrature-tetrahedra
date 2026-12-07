#!/bin/sh
# U(5,7,7,9): first positive solutions (margin anneal of the wider sweep). Anneal on the dispersion score,
# exact stiffness, kref 2,3 (lambda_max is 1e5-1e9 at the margin-push end points).
cd "$(dirname "$0")/../src"
run() { python p6_anneal.py ../results/p5_sweep_5779.json ../results/scratch/z_5779_$1.json ../results/p5_score_5779_$1.json \
  --objective score --kref 2,3 --walkers 5 --workers 5 --steps 2000 --floor 5e-4 > ../results/p5_score_5779_$1.log 2>&1; }
python -c "
import sys; sys.argv=['x']; import p6_anneal, json, pickle, os
from maxmin import setup, _G
d=json.load(open('../results/p5_sweep_5779.json')); setup(d['spec'])
f='../results/scratch/S3_p5_sweep_5779.pkl'
os.path.exists(f) or pickle.dump(p6_anneal.stiffness_tensor(_G['space']), open(f,'wb'))"
run 60_11000 &
run 64_11403 &
wait
