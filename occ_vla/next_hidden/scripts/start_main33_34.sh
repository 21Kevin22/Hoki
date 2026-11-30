#!/usr/bin/env bash
# Runs ON dlsta: PREREG (33) SWAP/C0S on GPUs 0,1 (OCC_SWAP=1 server) and (34) CQBGD3 on GPUs 2,3,4, in parallel.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
pids=()
for g in 0 1; do bash scripts/start_runner.sh $g main/jobs_main33_g$g.txt main33_g$g guided OCC_SWAP=1 & pids+=($!); sleep 20; done
for g in 2 3 4; do bash scripts/start_runner.sh $g main/jobs_main34_g$g.txt main34_g$g guided & pids+=($!); sleep 20; done
for p in "${pids[@]}"; do wait $p; done
sleep 5; echo MAIN33_34_DONE > results/logs/main33_34.done
