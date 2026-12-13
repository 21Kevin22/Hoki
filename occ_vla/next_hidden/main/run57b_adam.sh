#!/usr/bin/env bash
# PREREG (57) add. 1 on adam (copy of next_hidden_p47/results/logs/run57.sh): Qwen on GPU 0, pi0.5 on GPU 2, 60 states cheese57.
# Waits for the (59) add. 7 run (adam GPU 0) to end. NONE and ORACLE in parallel, QWEN -> BLIND in turn. Writes run57b.exit.
set -uo pipefail
D=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_p47; cd $D; LOG=$D/results/logs
until [ -f /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v59/results/logs/run59_partial.exit ]; do sleep 60; done
sleep 60
for G in 0 2; do
  n=$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l)
  g=$(nvidia-smi -i $G --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
  [ $n -eq 0 ] && [ $g -lt 95 ] || { echo "gpu$G busy n=$n g=$g" > $LOG/run57b.exit; exit 1; }
done
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
[ $m -lt 95 ] && [ $d -lt 95 ] || { echo "busy m=$m d=$d" > $LOG/run57b.exit; exit 1; }
( CUDA_VISIBLE_DEVICES=0 exec /home/ubuntu/slocal1/third_party/.venv_qwen37/bin/python main/qwen52_server.py --port 6058 ) > $LOG/qwen57b.log 2>&1 & QS=$!
( cd /home/ubuntu/slocal1/third_party/openpi && CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    exec .venv/bin/python scripts/serve_policy.py --env LIBERO --port 8058 ) > $LOG/server57b.log 2>&1 & SRV=$!
trap 'kill $SRV $QS 2>/dev/null; wait 2>/dev/null' EXIT
until grep -q "server listening" $LOG/server57b.log && grep -q "qwen52 ready" $LOG/qwen57b.log; do
  kill -0 $SRV 2>/dev/null && kill -0 $QS 2>/dev/null || { echo 1 > $LOG/run57b.exit; exit 1; }; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl PORT=8058 QWEN_PORT=6058 PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH
rc=0
( python main/run_cheese57b.py --cond NONE --idx 0-59 2>> $LOG/run57b_NONE.err | tee -a $LOG/run57b_NONE.log ) & NO=$!
( python main/run_cheese57b.py --cond ORACLE --idx 0-59 2>> $LOG/run57b_ORACLE.err | tee -a $LOG/run57b_ORACLE.log ) & OR=$!
for C in QWEN BLIND; do
  python main/run_cheese57b.py --cond $C --idx 0-59 2>> $LOG/run57b_$C.err | tee -a $LOG/run57b_$C.log || rc=1
done
wait $NO || rc=1; wait $OR || rc=1
echo $rc > $LOG/run57b.exit
