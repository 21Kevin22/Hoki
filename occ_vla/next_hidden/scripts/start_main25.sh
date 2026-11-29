#!/usr/bin/env bash
# Runs ON dlsta (PREREG (25)): SafeLIBERO, 3 conditions x 1,600 episodes. GPU 0-2 stock server (C0, CQB), GPU 3-4 guided (CQBG).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
E=(SCRIPT=main/run_safelibero.py SAFELIBERO_ROOT=/home/ubuntu/local/safelibero/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero/config NUM_STEPS_WAIT=20)
for g in 0 1 2; do nohup bash scripts/start_runner.sh $g main/jobs_main25_s$g.txt main25g$g stock "${E[@]}" > results/logs/start_main25g$g.log 2>&1 < /dev/null & sleep 20; done
for g in 3 4; do nohup bash scripts/start_runner.sh $g main/jobs_main25_g$((g-3)).txt main25g$g guided "${E[@]}" > results/logs/start_main25g$g.log 2>&1 < /dev/null & sleep 20; done
