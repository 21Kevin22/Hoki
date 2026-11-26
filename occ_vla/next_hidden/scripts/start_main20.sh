#!/usr/bin/env bash
# Runs ON dlsta (PREREG (20) main): CQBG lam 0.1 on the (11) scenes, guided server, one runner per GPU, 4 workers each.
# Single instance only (2026-11-26: a duplicate starter once shared ports); done marker only after every runner exits.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
exec 9> results/logs/start_main20.lock; flock -n 9 || { echo "another start_main20 is running"; exit 1; }
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
pids=()
for g in 0 1 2 3 4; do
  GPU=$g PORT=$((8000+g)) NO_BRANCH=1 SERVER=guided bash main/run_jobs_parallel_gpu.sh main/jobs_main20_g$g.txt main20g$g 4 > results/logs/main20g${g}_launch.log 2>&1 &
  pids+=($!); sleep 20
done
for p in "${pids[@]}"; do wait $p; done
echo MAIN20_DONE > results/logs/main20.done
