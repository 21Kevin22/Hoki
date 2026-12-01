#!/usr/bin/env bash
# (35): wait for the main35 step-3000 checkpoint to finish saving, stop the GPU-0 run, resume main35 on GPUs 1,2 (FSDP 2).
set -eo pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
CK=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/checkpoints35/pi05_libero_microwave35_lora/main35/3000
until ssh dlsta "[ -f $CK/_CHECKPOINT_METADATA ] && [ -d $CK/params ] && [ -d $CK/train_state ]"; do sleep 60; done
sleep 120   # let orbax finish writing
PID=$(ssh dlsta "pgrep -f 'train35[.]py --exp-name main35'")
echo "$(date -Is) checkpoint 3000 ready; stopping pid $PID"
ssh dlsta "kill -INT $PID"   # SIGINT: Python exits via KeyboardInterrupt and flushes the buffered loss lines
until ! ssh dlsta "pgrep -f 'train35_run.sh main35' >/dev/null"; do sleep 10; done
sleep 30
ssh dlsta "cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/logs && cp train35_main35.log train35_main35_part1_gpu0.log && cp monitor_train35_main35.log monitor_train35_main35_part1_gpu0.log"
REPO=occvla/microwave35_mix ALLOC=platform WARMUP=450 bash scripts/launch35.sh dlsta main35 1,2 32 7700 1500
echo "$(date -Is) relaunched"
