#!/usr/bin/env bash
# Runs ON dlsta: PREREG (34b) CQBGD4 on GPUs 0-4 (one runner per GPU).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
for g in 0 1 2 3 4; do flock -n results/logs/gpu$g.lock true || { echo "gpu$g locked, abort"; exit 1; }; done
pids=()
for g in 0 1 2 3 4; do bash scripts/start_runner.sh $g main/jobs_main34b_g$g.txt main34b_g$g guided & pids+=($!); sleep 20; done
for p in "${pids[@]}"; do wait $p; done
sleep 5; echo MAIN34B_DONE > results/logs/main34b.done
