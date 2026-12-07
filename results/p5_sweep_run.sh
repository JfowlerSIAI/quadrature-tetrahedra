#!/bin/sh
# Open-item follow-up: wider seed sweep of degree-5 spaces (the character filter allows one pattern per space,
# so "wider" means more starts and more spaces). Spaces with a result file are skipped, so the script resumes. New seed ranges, disjoint from the F16 runs (5.0e6-5.7e6).
cd "$(dirname "$0")/../src"
run() { pm=$1; tag=$(echo $pm | tr -d ,); [ -s ../results/p5_sweep_$tag.json ] && return; python maxmin.py --p 5 --pm $pm --pattern "$2" --starts $3 --workers 12 \
  --seed0 $4 --out ../results/p5_sweep_$tag.json > ../results/p5_sweep_$tag.log 2>&1; }
run 5,6,7,8 '[["V",1],["E2",1],["E",2],["F",3],["F6",1],["C",1],["I4",1],["I6",1],["I12",2]]' 200000 6300000
run 5,7,7,8 '[["V",1],["E",3],["F",3],["F6",1],["C",1],["I4",1],["I6",1],["I12",2]]' 200000 6700000
run 5,6,7,9 '[["V",1],["E2",1],["E",2],["F",3],["F6",1],["I4",2],["I12",4]]' 200000 6400000
run 5,7,8,9 '[["V",1],["E",3],["F",3],["F6",2],["I4",2],["I12",4]]' 200000 6800000
run 5,7,7,9 '[["V",1],["E",3],["F",3],["F6",1],["I4",2],["I12",4]]' 100000 6900000
run 5,6,8,9 '[["V",1],["E2",1],["E",2],["F",3],["F6",2],["I4",2],["I12",4]]' 100000 6500000
run 5,7,8,8 '[["V",1],["E",3],["F",3],["F6",2],["C",1],["I4",1],["I6",1],["I12",2]]' 100000 6600000
