#!/usr/bin/env bash
# Runs ON dlsta (PREREG (26)): wait until every (25) runner has finished, then run CHAIN A/B on GPU 0 and 1 (stock pi0.5 server).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
while ps -eo args | grep -q "[j]obs_main25_"; do sleep 120; done
sleep 30
nohup bash scripts/start_runner.sh 0 main/jobs_main26.txt main26g0 stock SCRIPT=main/run_chain26.py > results/logs/start_main26g0.log 2>&1 < /dev/null &
sleep 20
nohup bash scripts/start_runner.sh 1 main/jobs_main26_rev.txt main26g1 stock SCRIPT=main/run_chain26.py > results/logs/start_main26g1.log 2>&1 < /dev/null &
wait
