#!/bin/sh
# F28: N = 16 alone (the parallel batch ran out of RAM), with a guard that stops it if free RAM < 2 GB.
cd "$(dirname "$0")/../src"
O=../results; T=$O/meshhp_F28.times
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "start N16 solo $(date)" >> $T
python mesh_hp.py ../results/elements/ML4n88d.json --N 16 --space ../results/spaceopt_rule_n88d_k5_a91_S.json \
  --rule ../results/stiffness/atlas/CA-T3-11-91-PI-MPC.json --out $O/meshhp_ML4n88dSR_a91_N16.json > $O/meshhp_ML4n88dSR_a91_N16.log 2>&1 &
pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do
  free=$(powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)" | tr -d '\r')
  if awk "BEGIN{exit !($free < 2)}"; then kill $pid; echo "GUARD killed N16 free=$free $(date)" >> $T; fi
  sleep 5
done
wait $pid; echo "done N16 solo rc=$? $(date)" >> $T
