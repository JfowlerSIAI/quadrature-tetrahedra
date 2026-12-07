#!/bin/sh
# Margin annealing (p6_anneal_margin.py) of the best non-positive solutions from the wider degree-5 sweep.
cd "$(dirname "$0")"
python ../src/p6_anneal_margin.py p5_sweep_anneal_margin.json - --maxmin p5_sweep_5789.json p5_sweep_5779.json p5_sweep_5778_diverse.json \
  --top 6 --walkers 6 --steps 2000 --workers 10 > p5_sweep_anneal_margin.log 2>&1
