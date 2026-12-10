#!/usr/bin/env bash
# Kevin 2026-12-10「はい、その順番で進めて」: dlsta GPU 0 order = main16 -> main16 holes rerun -> (58) -> (56) training.
# Holes: main16 jobs with missing episodes (env-construction RandomizationError), rerun in the v58 copy (same tag, same states)
# with the v58 runner, new episodes copied into the main copy (identical actions for C0/CQBG, + construction retry; PREREG (58) 補足 3).
# Then run58_dlsta.sh. Writes $V/results/logs/chain58.exit; stops (no (58)) if main16 failed or holes remain.
set -uo pipefail
V=~/slocal1/Hoki/occ_vla/next_hidden_v58; MAIN=~/slocal1/Hoki/occ_vla/next_hidden; LOG=$V/results/logs; mkdir -p $LOG
until [ -f $MAIN/results/logs/main16.exit ]; do sleep 300; done
e=$(cat $MAIN/results/logs/main16.exit); echo "main16.exit=$e $(date)" > $LOG/chain58.log
[ "$e" = 0 ] || { echo "main16 exit $e" > $LOG/chain58.exit; exit 1; }
cd $MAIN
python3 $V/scripts/holes16.py main/jobs_main16.txt > main/jobs_main16_holes.txt 2>> $LOG/chain58.log || { echo "holes16 failed" > $LOG/chain58.exit; exit 1; }
for i in $(seq 120); do
  g=$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
  n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
  m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
  [ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] && break; echo "busy n=$n g=$g m=$m d=$d $(date)" >> $LOG/chain58.log; sleep 300
done
[ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] || { echo "resources busy" > $LOG/chain58.exit; exit 1; }
if grep -qv '^#' main/jobs_main16_holes.txt; then
  export SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config
  # run in the v58 copy (its runner writes under its own main/runs; verifier 2026-12-10), then copy the new episodes into
  # the main copy without overwriting anything there (.lock files excluded)
  cp main/jobs_main16_holes.txt $V/main/jobs_main16_holes.txt; cd $V
  export SL_STATES=main/sl_states/confirm16b SCRIPT=main/run_safelibero.py NUM_STEPS_WAIT=20 SERVER=guided GPU=0 PORT=8017 MUJOCO_GL=egl
  bash main/run_jobs_parallel_gpu.sh main/jobs_main16_holes.txt main16h 8; echo "holes run exit $? $(date)" >> $LOG/chain58.log
  for dd in main/runs/*_main16 main/runs/*_main16_l0 main/runs/*_main16_n2; do
    [ -d "$dd" ] && rsync -a --ignore-existing --exclude '*.lock' "$dd/" "$MAIN/$dd/" && echo "copied $dd $(ls $dd/*.json | wc -l) json" >> $LOG/chain58.log
  done
  cd $MAIN
  python3 $V/scripts/holes16.py main/jobs_main16.txt > main/jobs_main16_holes_after.txt 2>> $LOG/chain58.log || { echo "holes16 failed" > $LOG/chain58.exit; exit 1; }
  if grep -qv '^#' main/jobs_main16_holes_after.txt; then echo "holes remain" > $LOG/chain58.exit; exit 1; fi
fi
echo "holes clean $(date)" >> $LOG/chain58.log
bash $V/run58_dlsta.sh; r=$?
echo $r > $LOG/chain58.exit
