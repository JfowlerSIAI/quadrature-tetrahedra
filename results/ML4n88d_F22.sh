#!/bin/sh
# F22: certify ML4n88d, verify its band-tuned stiffness rule (C6-C8), mesh test N = 2-10.
cd "$(dirname "$0")/../src"
E=../results/elements
R=../results/stiffness/ML4n88d-stiffness-q59b.json
CH=../results/stiffness/atlas/CA-T3-09-59-PI-CH.json
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
( python hiprec.py ../results/p4_ML4n88d.jsonl 0 --out $E/ML4n88d-hiprec.json &&
  python certify.py ../results/p4_ML4n88d.jsonl $E/ML4n88d-hiprec.json --out $E/ML4n88d-certificate.json &&
  python certify_uni.py ../results/p4_ML4n88d.jsonl $E/ML4n88d-hiprec.json --out $E/ML4n88d-unisolvence-certificate.json
  python verify.py ../results/p4_ML4n88d.jsonl 0 ) > ../results/ML4n88d_certify.log 2>&1 &
python stiffness_verify.py $E/ML4n88d.json $R $CH --out ../results/stiffness/verify_ML4n88d.json > ../results/stiffness/verify_ML4n88d.log 2>&1 &
python cost_compare.py $E/ML4n88d.json --solver lanczos --rule $R --N 2,3,4,5,6,7,8 --out ../results/cost_ML4n88d_q59b.json > ../results/cost_ML4n88d_q59b.log 2>&1 &
python cost_compare.py $E/ML4n88d.json --solver lanczos --rule $R --N 9,10 --out ../results/cost_ML4n88d_q59b_N910.json > ../results/cost_ML4n88d_q59b_N910.log 2>&1 &
wait
