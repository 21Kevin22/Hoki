#!/usr/bin/env bash
# Requirement 2 TRIAL runs (plain LIBERO, NEW states only -- never the official init states) on dlsta, copy next_hidden_std.
#   bash main/try_std.sh states | render | roles | check | run      (GPU from $GPU, default 3; port $PORT, default 8061)
#   env: NAME (default trial), TASKS, KEEP (default 3), BASE (default 70000), NP (parallel jobs for states / render / check, default 1)
#   check = R59_CHECK_ONLY=1 CQBG-R runs (stop after the setup, no policy): the off rate and its reasons.
set -uo pipefail
S=~/slocal1/Hoki/occ_vla/next_hidden_std; V73=~/slocal1/Hoki/occ_vla/next_hidden_v73; cd $S; LOG=results/logs; mkdir -p $LOG
GPU=${GPU:-3}; PORT=${PORT:-8061}; WHAT=${1:?states|render|roles|run}
TASKS=${TASKS:-"libero_goal:0 libero_goal:2 libero_goal:3 libero_goal:5 libero_goal:7 libero_10:2 libero_10:3 libero_10:5 libero_10:9 libero_spatial:4 libero_object:0"}
NAME=${NAME:-trial}; KEEP=${KEEP:-3}; BASE=${BASE:-70000}; NP=${NP:-1}; HI=$((KEEP - 1))
ST=main/std_states/$NAME; F=main/std_frames/$NAME; RO=$S/main/roles_std/${NAME}_det; RD=main/roles_std/${NAME}_roles73
P='{"rho":0.8,"delta_m":0.03,"spheres":"hand_held_arm","lam":0.1,"roles_dir":"'$RD'"}'   # = jobs76.txt (R73)
export JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1 NUM_STEPS_WAIT=10
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
case $WHAT in
states)
  export ST BASE KEEP LOG
  printf '%s\n' $TASKS | xargs -P $NP -I{} bash -c 'python main/make_std_states.py --task {} --base $BASE --keep $KEEP --out $ST 2>>$LOG/std_${NAME:-x}_states.err | grep "^{" || echo "states failed for {}"' ;;
render)
  export ST F HI LOG
  for T in $TASKS; do for X in "" "--seg"; do echo "$T $X"; done; done | xargs -P $NP -I{} bash -c 'set -- {}; python main/render_std.py --task $1 --idx 0-$HI --states $ST --out $F $2 2>>$LOG/std_render.err | grep -c "^{"' | sort | uniq -c ;;
roles)
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python
  mkdir -p $RO && cp -p $V73/main/roles73/class_labels.json $RO/ && mkdir -p $RO/no_auto
  ( cd $V73 && $Y main/roles71.py map --frames $S/$F --data main/yolo73/data/data73.json --out $RO > $S/$LOG/try_std_map.log \
    && $Y main/roles71.py infer --frames $S/$F --weights main/yolo73/train/weights/best.pt --out $RO > $S/$LOG/try_std_infer.log \
    && $Y main/roles71.py roles --frames $S/$F --out $RO --auto $RO/no_auto > $S/$LOG/try_std_roles.log ) || { echo "roles failed"; exit 1; }
  python main/build_roles_std.py $RO/rec $RD $F ;;
check)
  export ST HI LOG P R59_CHECK_ONLY=1 PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
  printf '%s\n' $TASKS | xargs -P $NP -I{} bash -c 'python main/run_libero_std.py --cond CQBGRGT --task {} --idx 0-$HI --tag chk_'$NAME' --states $ST --params "$P" 2>>$LOG/std_check.err | grep "^{"' > $LOG/std_${NAME}_check.log
  n=$(wc -l < $LOG/std_${NAME}_check.log); want=$(( $(printf '%s\n' $TASKS | wc -l) * KEEP )); echo "check lines $n of $want"
  [ "$n" -eq "$want" ] || { echo "check incomplete (see $LOG/std_check.err)"; exit 1; } ;;
run)
  ( cd /home/ubuntu/slocal1/third_party/openpi && export XLA_PYTHON_CLIENT_PREALLOCATE=false
    exec .venv/bin/python $S/main/guided_server.py --port $PORT ) > $LOG/try_std_server.log 2>&1 & SRV=$!
  trap 'kill $SRV 2>/dev/null; wait 2>/dev/null' EXIT
  until grep -q "server listening" $LOG/try_std_server.log; do kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 5; done
  export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
  python main/warmup72.py $PORT >> $LOG/try_std_warmup.log 2>&1 || { echo "warmup failed"; exit 1; }
  for T in $TASKS; do echo "C0 $T {}"; echo "CQBGRGT $T $P"; done | \
    xargs -d '\n' -P 3 -I{} bash -c 'read -r C T Q <<< "$1"; python main/run_libero_std.py --cond $C --task $T --idx 0-$HI --tag try_std --states '$ST' --port '$PORT' --params "$Q" 2>> '$LOG'/try_std_${C}_${T/:/_}.err | grep "^{"' _ {} | tee -a $LOG/try_std_client.log
  echo TRY_STD_DONE | tee -a $LOG/try_std_client.log ;;
esac
