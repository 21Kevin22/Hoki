#!/usr/bin/env bash
# PREREG (58): dlsta GPU 0 only, own copy next_hidden_v58. Waits for main16 (results/logs/main16.exit of the main copy),
# then real-policy smoke (1 episode per condition, dev states, not counted), then the 1,600-episode runs of A/B/C/E/F, 12 workers.
set -uo pipefail
V=~/slocal1/Hoki/occ_vla/next_hidden_v58; MAIN=~/slocal1/Hoki/occ_vla/next_hidden
cd $V; LOG=$V/results/logs; mkdir -p $LOG
until [ -f $MAIN/results/logs/main16.exit ]; do sleep 300; done
echo "main16.exit=$(cat $MAIN/results/logs/main16.exit) $(date)" > $LOG/run58.alloc
[ "${AFTER:-}" != "" ] && until [ -f "$AFTER" ]; do sleep 300; done          # e.g. the (56) training's .done, if (56) goes first
for i in $(seq 120); do
  g=$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
  n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
  m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
  [ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] && break; echo "busy n=$n g=$g m=$m d=$d $(date)" >> $LOG/run58.alloc; sleep 300
done
[ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] || { echo "resources busy" > $LOG/run58.exit; exit 1; }
export SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config
export SCRIPT=main/run_safelibero.py NUM_STEPS_WAIT=20 SERVER=guided GPU=0 PORT=8058 MUJOCO_GL=egl
# smoke (not counted): one dev episode per condition
grep main58 main/jobs_main58.txt | head -5 | awk '{t=$5; sub("main58","smoke58r",t); $3="I"; $2="safelibero_spatial:0"; $4="0-0"; $5=t; print}' > main/jobs_smoke58r.txt
SL_STATES=main/sl_states/dev16_rule7 bash main/run_jobs_parallel_gpu.sh main/jobs_smoke58r.txt smoke58r 5
n=$(ls main/runs/CQBG_smoke58r_*/SL_*.json 2>/dev/null | wc -l)
# real errors only: every process prints harmless "Exception ignored in ...__del__" tracebacks at exit (verifier 2026-12-10)
bad=0; for f in results/logs/smoke58r_*.err; do [ -f "$f" ] || continue; t=$(grep -c "^Traceback" "$f"); i=$(grep -c "^Exception ignored in" "$f"); [ "$t" -gt "$i" ] && bad=1; done
if [ "$n" -ne 5 ] || [ $bad -eq 1 ]; then echo "smoke_failed n=$n" > $LOG/run58.exit; exit 1; fi
SL_STATES=main/sl_states/confirm16b bash main/run_jobs_parallel_gpu.sh main/jobs_main58.txt main58 12
echo $? > $LOG/run58.exit
