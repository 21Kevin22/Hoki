#!/usr/bin/env bash
# PREREG (85) suppl. 1: V1 recheck on NEW std states (base 120000, 40 x 4) with detector M (weights unchanged). Own states only.
#   NP=<jobs> GPU=<n> bash main/run85b_dlsta.sh states | render | detect   -> results/logs/run85b_<step>.exit
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden_v81; LOG=results/logs; mkdir -p $LOG
GPU=${GPU:-1}; NP=${NP:-8}; WHAT=${1:?step}
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU \
       CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
STD=~/slocal1/Hoki/occ_vla/next_hidden_std; FB=$STD/main/std_states/vis85v1b; D=main/vis85b
T40() { for s in spatial object goal 10; do for t in $(seq 0 9); do echo "libero_$s:$t"; done; done; }
export LOG STD FB D
case $WHAT in
states)
  rm -f $LOG/run85b_states.exit $LOG/run85b_states.err; rm -rf $FB
  T40 > $LOG/run85b_states_jobs.txt
  one() { ( cd $STD && NUM_STEPS_WAIT=10 python main/make_std_states.py --task $1 --base 120000 --keep 4 --out $FB ) \
            > $LOG/run85b_states_${1//:/_}.log 2>> $LOG/run85b_states.err; }
  export -f one
  xargs -d '\n' -P $NP -I{} bash -c 'one "$1"' _ {} < $LOG/run85b_states_jobs.txt
  python - <<'PY' | tee $LOG/run85b_states_counts.txt
import glob, json, os, numpy as np
d = os.path.expanduser("~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/vis85v1b")
c = {os.path.basename(p)[:-4]: len(np.load(p)["states"]) for p in sorted(glob.glob(d + "/*.npz"))}
r = dict(n=sum(c.values()), tasks=len(c), short={k: v for k, v in c.items() if v < 4}); print(json.dumps(r))
open("results/logs/run85b_states.exit", "w").write("0\n" if r["n"] == 160 and r["tasks"] == 40 else "1\n")
PY
  ;;
render)
  rm -rf $D $LOG/run85b_render_std.jsonl; rm -f $LOG/run85b_render.exit $LOG/run85b_render.err
  T40 > $LOG/run85b_render_jobs.txt
  one() { NUM_STEPS_WAIT=10 python main/render_vis83.py --family std --task $1 --idx 0-3 --states $FB --out $D/std --det-out $D/det \
            2>>$LOG/run85b_render.err | grep '^{' >> $LOG/run85b_render_std.jsonl; }
  export -f one
  xargs -d '\n' -P $NP -I{} bash -c 'one "$1"' _ {} < $LOG/run85b_render_jobs.txt
  n=$(wc -l < $LOG/run85b_render_std.jsonl); tb=$(grep -c '^Traceback' $LOG/run85b_render.err)
  echo "std=$n tracebacks=$tb" | tee $LOG/run85b_render_counts.txt
  [ "$n" -eq 160 ] && [ "$tb" -eq 0 ]; echo $? > $LOG/run85b_render.exit ;;
detect)
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python; RO=main/roles85b/M/fresh; rm -rf $RO; mkdir -p $RO; rm -f $LOG/run85b_detect.exit
  cp main/yolo85/data_M/class_labels.json $RO/
  $Y main/roles71.py map --frames $D/det --data main/yolo85/data_M/data85.json --out $RO > $LOG/run85b_map.log 2>&1 \
    && $Y main/infer85.py --frames $D/det --weights main/yolo85/M/weights/best.pt --out $RO > $LOG/run85b_infer.log 2>&1
  r=$?; md5sum main/yolo85/M/weights/best.pt > $LOG/run85b_weights.md5; echo $r | tee $LOG/run85b_detect.exit ;;
esac
