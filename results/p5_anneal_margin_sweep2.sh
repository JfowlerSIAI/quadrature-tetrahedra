#!/bin/sh
# Second margin-anneal round: U(5,7,8,9) restarted from the round-1 best point per solution (best -0.0027),
# with longer walks; and U(5,6,8,9) (best push margin -0.062) from its maxmin results.
cd "$(dirname "$0")"
python ../src/p6_anneal_margin.py p5_sweep_anneal_margin2.json p5_sweep_anneal_margin_5789_best.json \
  --pick 5789:43 5789:86 5789:47 5789:29 --maxmin p5_sweep_5689.json \
  --top 4 --walkers 6 --steps 4000 --workers 6 > p5_sweep_anneal_margin2.log 2>&1
# Round 3 (U(5,7,8,8), after its sweep finished):
# python ../src/p6_anneal_margin.py p5_sweep_anneal_margin3.json - --maxmin p5_sweep_5788.json --top 4 --walkers 6 --steps 4000 --workers 12
