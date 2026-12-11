#!/bin/sh
# F23: a degree-11 stiffness rule for ML5n129q that keeps the mesh rate near 2p = 10 (F22 open item).
# Stage A: high-precision signed Bloch dispersion (bloch_hp.py) of exact, A91, CH98, JS110 at kh 0.5-3.
# Stage B: rule families optimized for the rate objective (worst constant |delta|/kh^10 over kh 0.5-1.25).
cd "$(dirname "$0")/../src"
E=../results/elements/ML5n129q.json
AT=../results/stiffness/atlas
O=../results/stiffness/rate
mkdir -p $O
W=${WORKERS:-4}
RK=0.5,0.75,1,1.25

stage_a() {
  python bloch_hp.py $E --rules exact $AT/CA-T3-11-91-PI-MPC.json $AT/CA-T3-11-98-PI-CH.json $AT/CA-T3-11-110-PI-JS.json \
      --ks 0.5,0.75,1,1.25,1.5,2,3 --band $RK --check --out $O/ML5n129q_rules.json > $O/ML5n129q_rules.log 2>&1
}

opt() {  # opt NAME RULE [extra args]
  name=$1; rule=$2; shift 2
  python stiffness_family.py opt $E $rule --element ML5n129 --rate-ks $RK --workers $W --iters 60 --sigma 0.003 \
      --name $name --out $O/fam_$name.json "$@" > $O/fam_$name.log 2>&1
}

stage_b() {  # three at a time
  opt r98 $AT/CA-T3-11-98-PI-CH.json &
  opt r110 $AT/CA-T3-11-110-PI-JS.json &
  opt r98a24s1 $AT/CA-T3-11-98-PI-CH.json --add I24 --add-seed 1 &
  wait
  opt r98a24s2 $AT/CA-T3-11-98-PI-CH.json --add I24 --add-seed 2 &
  opt r98a12 $AT/CA-T3-11-98-PI-CH.json --add I12 --add-seed 3 &
  opt r98a2424 $AT/CA-T3-11-98-PI-CH.json --add I24,I24 --add-seed 4 &
  wait
  opt r110a24 $AT/CA-T3-11-110-PI-JS.json --add I24 --add-seed 5 &
  opt r98a2412 $AT/CA-T3-11-98-PI-CH.json --add I24,I12 --add-seed 6 &
  opt r98a242424 $AT/CA-T3-11-98-PI-CH.json --add I24,I24,I24 --add-seed 7 &
  wait
}

case "${1:-all}" in
  a) stage_a ;;
  b) stage_b ;;
  all) stage_a; stage_b ;;
esac
