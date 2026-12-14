#!/bin/sh
# F26: stiffness rules for the F25 face-move spaces (ML4n88d-S: C8 = full degree 11; ML5n129q-S: full degree 13),
# family optimization for the rate objective (stiffness_family.py opt --space, compass search) as in F23.
cd "$(dirname "$0")/../src"
export OMP_NUM_THREADS=1
AT=../results/stiffness/atlas
O=../results/stiffness/rate
E4=../results/elements/ML4n88d.json;  S4=../results/spaceopt_score_n88d_k5_face.json
E5=../results/elements/ML5n129q.json; S5=../results/spaceopt_score_n129q_k6_face.json
W=${WORKERS:-3}

opt4() {  # opt4 NAME RULE [extra args]
  name=$1; rule=$2; shift 2
  python stiffness_family.py opt $E4 $rule --element ML4n88 --space $S4 --rate-ks 0.75,1,1.25,1.5,2,2.5 \
      --workers $W --iters 60 --sigma 0.003 --name $name --out $O/fam4S_$name.json "$@" > $O/fam4S_$name.log 2>&1
}
opt5() {
  name=$1; rule=$2; shift 2
  python stiffness_family.py opt $E5 $rule --element ML5n129 --space $S5 --rate-ks 0.75,1,1.25,1.5,2 \
      --workers $W --iters 60 --sigma 0.003 --name $name --out $O/fam5S_$name.json "$@" > $O/fam5S_$name.log 2>&1
}

stage4() {
  opt4 a91 $AT/CA-T3-11-91-PI-MPC.json &
  opt4 ch98 $AT/CA-T3-11-98-PI-CH.json &
  opt4 js110 $AT/CA-T3-11-110-PI-JS.json &
  opt4 ch98a24s1 $AT/CA-T3-11-98-PI-CH.json --add I24 --add-seed 1 &
  opt4 a91a24s2 $AT/CA-T3-11-91-PI-MPC.json --add I24 --add-seed 2 &
  opt4 ch98a2424 $AT/CA-T3-11-98-PI-CH.json --add I24,I24 --add-seed 4 &
  wait
}
stage5() {
  opt5 mpc203 $AT/CA-T3-15-203-PI-MPC.json &
  opt5 ch209 $AT/CA-T3-15-209-PI-CH.json &
  wait
}
case "${1:-all}" in
  4) stage4 ;;
  5) stage5 ;;
  all) stage4 & stage5; wait ;;
esac
