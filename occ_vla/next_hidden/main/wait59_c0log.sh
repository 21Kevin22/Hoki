#!/usr/bin/env bash
# PREREG (59) 追記 4, dlsta. Kevin 2026-12-11「a2で、cpu やGpuの容量などを気にしながら試して」.
# Waits for chain58 (next_hidden_v58/results/logs/chain58.exit), then: GPU 0 free and resources < 95 %,
# apply the (59) patch to stowsafe kit v5 (backup of the 4 files first), then run59_dlsta.sh c0log (C0LOG, 96 dev states,
# 5 workers, guided server on port 8059). The dev step-20 renders were made by hand on 2026-12-11 (not here).
# Writes $V/results/logs/wait59.log and wait59.done (content = what happened). Starts nothing if chain58 did not exit 0.
set -uo pipefail
V=~/slocal1/Hoki/occ_vla/next_hidden_v59; C58=~/slocal1/Hoki/occ_vla/next_hidden_v58/results/logs/chain58.exit
KIT=/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe
LOG=$V/results/logs; mkdir -p $LOG; W=$LOG/wait59_c0log.log
done_() { echo "$1" > $LOG/wait59_c0log.done; echo "done: $1 $(date)" >> $W; exit 0; }
echo "start $(date)" >> $W
until [ -f $C58 ]; do sleep 600; done
e=$(cat $C58); echo "chain58.exit=$e $(date)" >> $W
[ "$e" = 0 ] || done_ "chain58 exit $e: not started"
for i in $(seq 288); do
  g=$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
  n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
  m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
  [ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] && break
  echo "busy n=$n g=$g m=$m d=$d $(date)" >> $W; sleep 300
done
[ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] || done_ "GPU 0 / resources busy for 24 h: not started"
if [ ! -f $KIT/stowsafe/camera_geom.py ]; then
  B=$KIT/../backup_before_v59; mkdir -p $B/stowsafe
  cp -a $KIT/stowsafe/__init__.py $KIT/stowsafe/perception.py $KIT/stowsafe/stowsafe.py $B/stowsafe/
  ( cd $KIT && patch -p1 --dry-run < $V/main/stowsafe_v59.patch >> $W 2>&1 && patch -p1 < $V/main/stowsafe_v59.patch >> $W 2>&1 ) \
    || done_ "kit patch failed: not started"
  echo "kit v5 patched (backup in $B) $(date)" >> $W
fi
bash $V/main/run59_dlsta.sh c0log >> $W 2>&1
done_ "c0log finished, run59_c0log.exit=$(cat $LOG/run59_c0log.exit 2>/dev/null || echo missing), $(ls $V/main/runs/C0LOG_main59dev_C0/*_c0log.npz 2>/dev/null | wc -l) c0log files"
