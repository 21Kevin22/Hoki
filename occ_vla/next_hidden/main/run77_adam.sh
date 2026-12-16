#!/usr/bin/env bash
# PREREG (77) stage 1 on adam: Qwen (qwen77_server) on GPU 0, pi0.5 (pi05_libero) on GPU 2, simulator rendering (EGL) on GPU 1.
#   bash main/run77_adam.sh smoke   : 1 episode per condition on the DEV states gen76_dev (idx 0 / 6 / 12 / 18), not counted,
#                                     output main/runs/smoke77, exit file results/logs/run77_smoke.exit
#   bash main/run77_adam.sh main    : states main77, ORACLE / QWEN / QWEN_OBJ / BLIND x 60 (two halves each in parallel) and
#                                     NONE x 20 (idx 0-4, 15-19, 30-34, 45-49 = 5 per group), output main/runs/main77,
#                                     exit file results/logs/run77_main.exit
# Starts only if GPU 0 and 2 each have >= 10 GiB free (other people's pi0.5 servers stay where they are), host memory < 95 %
# and disk < 90 %. Our two servers are stopped on exit.
set -uo pipefail
MODE=${1:?smoke or main}
D=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_p47; cd $D; LOG=$D/results/logs; E=$LOG/run77_$MODE.exit
rm -f $E
free_mib() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits; }
[ "$(free_mib 0)" -ge 10240 ] && [ "$(free_mib 2)" -ge 10240 ] || { echo "gpu busy: free0=$(free_mib 0) free2=$(free_mib 2)" > $E; exit 1; }
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
[ $m -lt 95 ] && [ $d -lt 90 ] || { echo "busy m=$m d=$d" > $E; exit 1; }
( CUDA_VISIBLE_DEVICES=0 exec /home/ubuntu/slocal1/third_party/.venv_qwen37/bin/python main/qwen77_server.py --port 6077 ) > $LOG/qwen77_$MODE.log 2>&1 & QS=$!
( cd /home/ubuntu/slocal1/third_party/openpi && CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    exec .venv/bin/python scripts/serve_policy.py --env LIBERO --port 8077 ) > $LOG/server77_$MODE.log 2>&1 & SRV=$!
trap 'kill $SRV $QS 2>/dev/null; wait 2>/dev/null' EXIT
until grep -q "server listening" $LOG/server77_$MODE.log && grep -q "qwen77 ready" $LOG/qwen77_$MODE.log; do
  kill -0 $SRV 2>/dev/null && kill -0 $QS 2>/dev/null || { echo "server died" > $E; exit 1; }; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PORT=8077 QWEN_PORT=6077 OMP_NUM_THREADS=4 \
       PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH
pids=()
job() {   # job <cond> <idx> <states> <out>
  ( python main/run77.py --cond $1 --idx $2 --states $3 --out $4 >> $LOG/run77_${MODE}_$1_$2.log 2>> $LOG/run77_${MODE}_$1_$2.err ) & pids+=($!)
}
if [ "$MODE" = smoke ]; then
  job ORACLE 0-0 gen76_dev main/runs/smoke77; job QWEN 6-6 gen76_dev main/runs/smoke77
  job QWEN_OBJ 12-12 gen76_dev main/runs/smoke77; job BLIND 18-18 gen76_dev main/runs/smoke77
  job NONE 0-0 gen76_dev main/runs/smoke77
else
  for C in ORACLE QWEN QWEN_OBJ BLIND; do job $C 0-29 main77 main/runs/main77; job $C 30-59 main77 main/runs/main77; done
  for I in 0-4 15-19 30-34 45-49; do job NONE $I main77 main/runs/main77; done
fi
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
echo $rc > $E
