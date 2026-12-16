#!/usr/bin/env bash
# PREREG (76) on dlsta GPU 0 (copy next_hidden_v72): the main study of privilege-free CQBG-R (R73 setup) on confirm16b.
#   bash run76_dlsta.sh prep     copy confirm16b states from next_hidden_v58, md5 equal across the 3 copies
#   bash run76_dlsta.sh render   step-20 renders (default + --seg) of all 1,600 states, 4 workers (no policy)
#   bash run76_dlsta.sh roles    (73) detector on the renders (copy next_hidden_v73, .venv_yolo) -> roles records
#   bash run76_dlsta.sh check    R59_CHECK_ONLY=1 (stop at step 20, no policy) on all 1,600 + md5 check + 10 % gate
#   bash run76_dlsta.sh smoke    2 dev lines (C0LOG, CQBGRGT; dev states only), 2 workers
#   bash run76_dlsta.sh run      640 lines (3,200 episodes), 5 workers
# No JAX compilation cache, no __pycache__. The lock fd is closed for children (the (73) relaunch lesson).
set -uo pipefail
V=~/slocal1/Hoki/occ_vla/next_hidden_v72; V73=~/slocal1/Hoki/occ_vla/next_hidden_v73; cd $V; LOG=results/logs; mkdir -p $LOG
exec 9> $LOG/run76.lock; flock -n 9 || { echo "another run76 starter holds the lock"; exit 1; }
WHAT=${1:?prep|render|roles|check|smoke|run}
g=$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
echo "$WHAT gpu_procs=$n gpu=$g mem=$m disk=$d $(date)" >> $LOG/run76.alloc
[ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] || { echo "busy n=$n g=$g m=$m d=$d" | tee $LOG/run76_$WHAT.exit; exit 1; }
[ -f /home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe/stowsafe/camera_geom.py ] || { echo "kit v5 not patched" | tee $LOG/run76_$WHAT.exit; exit 1; }
export SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 NUM_STEPS_WAIT=20
export JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1
ST=main/sl_states/confirm16b; F=main/step20_59/confirm16b; RD=main/roles59/confirm16b_roles73
case $WHAT in
prep)
  [ -e $ST ] && { echo "$ST exists" | tee $LOG/run76_prep.exit; exit 1; }
  mkdir -p $ST && cp -p ../next_hidden_v58/$ST/* $ST/
  r=0
  for o in ../next_hidden_v58 ../next_hidden_v59 ../next_hidden; do
    diff <(cd $o/$ST && md5sum * | sort -k2) <(cd $ST && md5sum * | sort -k2) > /dev/null || { echo "differs from $o"; r=1; }
  done
  ls $ST | wc -l; echo $r > $LOG/run76_prep.exit ;;
render)
  [ -e $F ] && { echo "$F exists" | tee $LOG/run76_render.exit; exit 1; }
  source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
  export ST F
  one() { read -r TASK SPLIT IDX <<< "$1"
          for S in "" "--seg"; do python main/render59_step20.py --task $TASK --split $SPLIT --idx $IDX --states $ST --out $F $S \
              2>> results/logs/render76.err | grep '^{'; done; }
  export -f one
  grep -v -E '^\s*(#|$)' main/jobs59_render_confirm.txt | xargs -d '\n' -P 4 -I{} bash -c 'one "$@"' _ {} > $LOG/render76.log
  python main/check59.py md5 --step20 $F > $LOG/render76_md5.json; echo $? > $LOG/run76_render.exit ;;
roles)
  [ -e $RD ] && { echo "$RD exists" | tee $LOG/run76_roles.exit; exit 1; }
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python; O=main/roles76
  ( cd $V73 && [ ! -e $O ] && mkdir -p $O && cp -p main/roles73/class_labels.json $O/ \
    && $Y main/roles71.py map --frames $V/$F --data main/yolo73/data/data73.json --out $O > $V/$LOG/roles76_map.log \
    && $Y -c 'import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); sys.exit(0 if a==b else 1)' \
          main/roles73/phrase2class.json $O/phrase2class.json \
    && $Y main/roles71.py infer --frames $V/$F --weights main/yolo73/train/weights/best.pt --out $O > $V/$LOG/roles76_infer.log \
    && $Y main/roles71.py roles --frames $V/$F --out $O --auto $O/no_auto > $V/$LOG/roles76_roles.log ) \
  || { echo "roles stage failed (map differs from (73) or a stage crashed)" | tee $LOG/run76_roles.exit; exit 1; }
  source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
  python main/build_roles76.py $V73/main/roles76/rec $RD > $LOG/roles76_build.log; echo $? > $LOG/run76_roles.exit ;;
check)
  source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
  export R59_CHECK_ONLY=1 ST
  export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH   # as run_jobs_parallel_gpu.sh
  one() { read -r COND TASK SPLIT IDX TAG PARAMS <<< "$1"
          SL_STATES=$ST python main/run_safelibero.py --cond $COND --task $TASK --split $SPLIT --idx $IDX --tag $TAG --params "$PARAMS" \
              2>> results/logs/check76.err | grep '^{'; }
  export -f one
  grep -v -E '^\s*(#|$)' main/jobs76_check.txt | xargs -d '\n' -P 4 -I{} bash -c 'one "$@"' _ {} > $LOG/check76.log
  python main/check59.py md5 --step20 $F --runs main/runs > $LOG/check76_md5.json; r=$?
  python - <<'PY' > $LOG/check76_gate.json; g=$?
import glob, json, collections, sys
fs = sorted(glob.glob("main/runs/CQBGRGT_check76_conf/SL_*.json"))
off = collections.Counter(str((json.load(open(f)).get("r59") or {}).get("off")) for f in fs)
und = sum(v for k, v in off.items() if k != "None"); rate = und / len(fs) if fs else None
ok = len(fs) == 1600 and rate <= 0.10
print(json.dumps(dict(n=len(fs), undetermined=und, rate=rate, by_reason=dict(off), ok=ok), indent=1)); sys.exit(0 if ok else 1)
PY
  echo "md5=$r gate=$g" > $LOG/run76_check.exit ;;
smoke|run)
  python3 -c 'import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
try: s.bind(("0.0.0.0",8059))
except OSError: sys.exit(1)' || { echo "port 8059 in use" | tee $LOG/run76_$WHAT.exit; exit 1; }
  export SCRIPT=main/run_safelibero.py SERVER=guided GPU=0 PORT=8059 GUIDED_SERVER=$V/main/guided_server.py
  if [ $WHAT = smoke ]; then
    SL_STATES=main/sl_states/dev16_rule7 bash main/run_jobs72.sh main/jobs76_smoke.txt run76_smoke 2 9>&-
  else
    [ -d $RD ] && [ "$(cat $LOG/run76_check.exit 2>/dev/null)" = "md5=0 gate=0" ] || { echo "check not passed" | tee $LOG/run76_run.exit; exit 1; }
    SL_STATES=$ST bash main/run_jobs72.sh main/jobs76.txt run76_run 5 9>&-
  fi
  echo $? > $LOG/run76_$WHAT.exit ;;
esac
