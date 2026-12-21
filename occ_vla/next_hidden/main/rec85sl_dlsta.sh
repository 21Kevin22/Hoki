#!/usr/bin/env bash
# PREREG (85) suppl. 4 §3.2: CQBG-R (R73) records for the 320 NEW SafeLIBERO states (main/sl_states/main85), made as (73) / (79):
# step-20 front frame + depth (render59_step20.py, default and --seg), roles from the (73) detector (roles71.py in the copy
# next_hidden_v73: weights main/yolo73/train/weights/best.pt md5 4be2bd0e...), obstacles from the step-20 depth
# (build_roles_std.py, the same record call as build_roles73.py), then the step-20 check (R59_CHECK_ONLY=1 run of CQBGRGT
# with the R73 params on all 320 + check59.py md5). No policy. Own states only.
#   GPU=<n> bash main/rec85sl_dlsta.sh render|roles|check       (dlsta, copy next_hidden_v81)
set -uo pipefail
V=$(pwd); V73=~/slocal1/Hoki/occ_vla/next_hidden_v73; LOG=results/logs; mkdir -p $LOG
WHAT=${1:?render|roles|check}; GPU=${GPU:?set GPU}; E=$LOG/rec85sl_$WHAT.exit
ST=main/sl_states/main85; F=main/step20_85/main85; RO=$V/main/roles85sl/main85_det; RD=main/roles85sl/main85_roles73
CK=main/runs/CQBGRGT_check85sl; NWANT=320
P='{"rho":0.8,"delta_m":0.03,"spheres":"hand_held_arm","lam":0.1,"roles_dir":"'$RD'"}'   # = R73 (main/jobs73.txt)
g=$(nvidia-smi -i $GPU --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
u=$(nvidia-smi -i $GPU --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -dc 0-9)
d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
echo "$WHAT gpu=$GPU mem=$g util=$u disk=$d $(date)" >> $LOG/rec85sl.alloc
[ $g -lt 50 ] && [ $d -lt 90 ] || { echo "busy g=$g d=$d" | tee $E; exit 1; }
[ -f /home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe/stowsafe/camera_geom.py ] || { echo "kit v5 not patched" | tee $E; exit 1; }
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} PYTHONDONTWRITEBYTECODE=1
export SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU NUM_STEPS_WAIT=20 SL_STATES=$ST
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
JOBS=$(ls $ST/*.npz | xargs -n1 basename | sed 's/\.npz$//' | awk -F_ '{print "safelibero_"$1":"$2" "$3}')   # goal_0_I -> safelibero_goal:0 I
case $WHAT in
render)
  [ -e $F ] && { echo "$F exists" | tee $E; exit 1; }
  printf '%s\n' "$JOBS" | while read -r T L; do for S in "" "--seg"; do echo "$T $L $S"; done; done \
    | xargs -P 6 -I{} bash -c 'set -- {}; python main/render59_step20.py --task $1 --split $2 --idx 0-9 --out '$F' $3 2>> '$LOG'/rec85sl_render.err | grep "^{"' > $LOG/rec85sl_render.log
  r=$(ls $F/SL_*_ep[0-9][0-9].npz | wc -l); s=$(ls $F/SL_*_seg.npz | wc -l); p=$(ls $F/SL_*.png | wc -l)
  echo "npz=$r seg=$s png=$p want=$NWANT" | tee $E; [ $r -eq $NWANT ] && [ $s -eq $NWANT ] && [ $p -eq $NWANT ] ;;
roles)
  [ -e $RD ] && { echo "$RD exists" | tee $E; exit 1; }
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python
  ( cd $V73 && [ ! -e $RO ] && mkdir -p $RO/no_auto && cp -p main/roles73/class_labels.json $RO/ \
    && $Y main/roles71.py map --frames $V/$F --data main/yolo73/data/data73.json --out $RO > $V/$LOG/rec85sl_map.log \
    && $Y -c 'import json,sys
a,b=(json.load(open(p)) for p in sys.argv[1:])
same=all(a[k]==b[k] for k in ("classes","conf","syn")) and all(a["map"][i]==b["map"][i] for i in set(a["map"])&set(b["map"]))
print("phrase table vs (73): shared instructions", len(set(a["map"])&set(b["map"])), "of", len(b["map"]), "same", same); sys.exit(0 if same else 1)' \
          main/roles73/phrase2class.json $RO/phrase2class.json >> $V/$LOG/rec85sl_map.log \
    && $Y main/roles71.py infer --frames $V/$F --weights main/yolo73/train/weights/best.pt --out $RO > $V/$LOG/rec85sl_infer.log \
    && $Y main/roles71.py roles --frames $V/$F --out $RO --auto $RO/no_auto > $V/$LOG/rec85sl_roles.log ) \
  || { echo "roles stage failed (phrase table differs from (73) or a stage crashed)" | tee $E; exit 1; }
  python main/build_roles_std.py $RO/rec $RD $F > $LOG/rec85sl_build.log; r=$?; cat $LOG/rec85sl_build.log; echo "build=$r" | tee $E; exit $r ;;
check)
  [ -e $CK ] && { echo "$CK exists" | tee $E; exit 1; }
  export R59_CHECK_ONLY=1
  printf '%s\n' "$JOBS" | xargs -P 6 -I{} bash -c 'set -- {}; python main/run_safelibero.py --cond CQBGRGT --task $1 --split $2 --idx 0-9 --tag check85sl --params '"'"$P"'"' 2>> '$LOG'/rec85sl_check.err | grep "^{"' > $LOG/rec85sl_check.log
  T=$(mktemp -d -p results); ln -s $V/$CK $T/
  python main/check59.py md5 --step20 $F --runs $T > $LOG/rec85sl_check_md5.json; r=$?; rm -rf $T
  k=$(ls $CK/SL_*.json | wc -l)
  echo "md5=$r n=$k want=$NWANT" | tee $E; [ $r -eq 0 ] && [ $k -eq $NWANT ] ;;
esac
