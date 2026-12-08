#!/bin/sh
# F22 round 2: node anneal on the band objective with the band-tuned CH59 family member (ML4n88d_ch59_band_opt_band) in the loop.
cd "$(dirname "$0")/../src"
R=../results/stiffness/fam/ML4n88d_ch59_band_opt_band.json
REFS=1.567,3.249,16.41,45.47,94.68
run() { python p6_anneal.py ../results/p4_maxmin_4567.json $1 ../results/p4_band2_$2.json --rule $R \
  --objective band --kref 1.25,1.5,2,2.5,3 --refs $REFS --walkers 4 --workers 4 --steps 2000 \
  --floor 5e-4 > ../results/p4_band2_$2.log 2>&1; }
run ../results/p4_band_b.json b &
run ../results/p4_band_0.json 0 &
run ../results/p4_band_c.json c &
wait
