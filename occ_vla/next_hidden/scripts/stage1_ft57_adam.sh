#!/usr/bin/env bash
# PREREG (57) add. 2 stage 1 on adam (called by stage1_ft57.sh): FT57 server on GPU 2, 20 dev states, 5 clients, 1,000 steps.
set -uo pipefail
D=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_p47; cd $D; LOG=$D/results/logs; G=2; STEP=${STEP:-1500}
CK=$D/checkpoints57e2e/pi05_libero_cheese57e2e_lora/ft57/$STEP; OUT=main/runs/ft57_stage1_$STEP
n=$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l); u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9)
[ $n -eq 0 ] && [ $u -lt 1000 ] || { echo "gpu$G busy n=$n u=$u"; exit 2; }
( cd /home/ubuntu/slocal1/third_party/openpi && CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false \
    exec .venv/bin/python $D/main/serve57e2e.py --ckpt $CK --port 8056 ) > $LOG/serve_ft57_$STEP.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null; wait 2>/dev/null' EXIT
until grep -q "Creating server\|server listening" $LOG/serve_ft57_$STEP.log; do kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 5; done
sleep 10
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export CUDA_VISIBLE_DEVICES=$G MUJOCO_GL=egl PORT=8056 PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH
pids=()
for r in 0-3 4-7 8-11 12-15 16-19; do
  python main/run_cheese57e.py --cond NONE --states cheese53c_dev --idx $r --max-steps 1000 --out $OUT 2>> $LOG/stage1_ft57_$STEP.err >> $LOG/stage1_ft57_$STEP.log & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
exit $rc
