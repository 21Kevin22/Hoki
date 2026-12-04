#!/usr/bin/env bash
# wait for the 12 parallel dev/lower refill chunks (8040-8099), then rerun stage2
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/k42
while [ $(ls init/dev/lower/r80[4-9]*/done 2>/dev/null | wc -l) -lt 12 ]; do
  if ! ps -eo args | grep -q "[b]uild_init_states.py --n 5 --max-tries 5 --seed-start 80"; then
    sleep 5; [ $(ls init/dev/lower/r80[4-9]*/done 2>/dev/null | wc -l) -lt 12 ] && { echo "CHUNK FAILED"; exit 1; }
  fi
  sleep 20
done
rm -f stage2.err
./stage2.sh > logs/stage2_b.log 2>&1; echo "stage2 rc=$?"; cat stage2.err 2>/dev/null; cat states/counts.json
