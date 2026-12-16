#!/bin/sh
# F29: families of the rotation-only atlas rules (A91, MPC203; R12 orbits, stiffness_chiral.py) and rules for
# ML5n156a-A, by stiffness_family.py opt (compass search, rate objective) on fixed spaces.
cd "$(dirname "$0")/../src"
export OMP_NUM_THREADS=1
AT=../results/stiffness/atlas
O=../results/stiffness/rate
E4=../results/elements/ML4n88d.json;  S4R=../results/spaceopt_rule_n88d_k5_a91_S.json   # ML4n88d-SR
E5=../results/elements/ML5n129q.json; S5=../results/spaceopt_score_n129q_k6_face.json    # ML5n129q-S
E6=../results/elements/ML5n156a.json; S6=../results/spaceopt_score_n156_k6_face.json     # ML5n156a-A
W=${WORKERS:-3}

opt4() {  # A91 is isolated at full degree 11 (33 equations incl. 6 alternating, 33 unknowns): grow it
  name=$1; rule=$2; shift 2
  python stiffness_family.py opt $E4 $rule --element ML4n88 --space $S4R --rate-ks 0.5,0.75,1,1.25,1.5,2,2.5 \
      --workers $W --iters 60 --sigma 0.003 --name $name --out $O/fam4R_$name.json "$@" > $O/fam4R_$name.log 2>&1
}
opt5() {
  name=$1; rule=$2; shift 2
  python stiffness_family.py opt $E5 $rule --element ML5n129 --space $S5 --rate-ks 0.75,1,1.25,1.5,2 \
      --workers $W --iters 60 --sigma 0.003 --name $name --out $O/fam5S_$name.json "$@" > $O/fam5S_$name.log 2>&1
}
opt6() {
  name=$1; rule=$2; shift 2
  python stiffness_family.py opt $E6 $rule --element ML5n156 --space $S6 --rate-ks 0.75,1,1.25,1.5,2 \
      --workers $W --iters 60 --sigma 0.003 --name $name --out $O/fam156A_$name.json "$@" > $O/fam156A_$name.log 2>&1
}
case "$1" in
  4) opt4 a91i4 $AT/CA-T3-11-91-PI-MPC.json --add I4 --add-seed 1 &
     opt4 a91r12 $AT/CA-T3-11-91-PI-MPC.json --add R12 --add-seed 2 &
     opt4 a91i24 $AT/CA-T3-11-91-PI-MPC.json --add I24 --add-seed 3 &
     wait ;;
  5) opt5 mpc203 $AT/CA-T3-15-203-PI-MPC.json ;;
  6) opt6 "$2" "$3" ;;
esac
