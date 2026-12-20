#!/usr/bin/env bash
# PREREG (83) stage 0 on dlsta (copy next_hidden_v81). Own states only, never the official init states.
#   GPU=<n> NP=<jobs> bash main/run83_dlsta.sh render   -> main/vis83/{std,dev}/ (render_vis83.py pos / neg pairs), one json line per
#       state in results/logs/run83_render_{std,dev}.jsonl; results/logs/run83_render.exit (0 = 200 std + 96 dev lines, no traceback).
#   GPU=<n> NP=<jobs> bash main/run83_dlsta.sh renderobs -> suppl. 1 gate 2: SafeLIBERO dev 96 with the workspace obstacle hidden
#       (--hide obstacle) -> main/vis83/devobs/, results/logs/run83_renderobs.jsonl, run83_renderobs.exit.
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden_v81; LOG=results/logs; mkdir -p $LOG
GPU=${GPU:?GPU}; NP=${NP:-4}; WHAT=${1:?render}
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU \
       CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
STD_ST=~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/all40
case $WHAT in
render)
  rm -f $LOG/run83_render.exit $LOG/run83_render_{std,dev}.jsonl $LOG/run83_render.err
  for s in spatial object goal 10; do for t in $(seq 0 9); do echo "std libero_$s:$t"; done; done > $LOG/run83_jobs.txt
  for s in goal long object spatial; do for t in 0 1 2 3; do for l in I II; do echo "dev safelibero_$s:$t $l"; done; done; done >> $LOG/run83_jobs.txt
  one() {
    read -r F T L <<< "$1"
    if [ "$F" = std ]; then
      NUM_STEPS_WAIT=10 python main/render_vis83.py --family std --task $T --idx 0-4 --states $STD_ST --out main/vis83/std \
        2>>$LOG/run83_render.err | grep '^{' >> $LOG/run83_render_std.jsonl
    else
      NUM_STEPS_WAIT=20 SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero \
        SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config \
        python main/render_vis83.py --family sl --task $T --split $L --idx 0-2 --states main/sl_states/dev16_rule7 --out main/vis83/dev \
        2>>$LOG/run83_render.err | grep '^{' >> $LOG/run83_render_dev.jsonl
    fi
  }
  export -f one; export LOG STD_ST
  xargs -d '\n' -P $NP -I{} bash -c 'one "$1"' _ {} < $LOG/run83_jobs.txt
  ns=$(wc -l < $LOG/run83_render_std.jsonl); nd=$(wc -l < $LOG/run83_render_dev.jsonl); tb=$(grep -c '^Traceback' $LOG/run83_render.err)
  echo "std=$ns dev=$nd tracebacks=$tb" | tee $LOG/run83_render_counts.txt
  [ "$ns" -eq 200 ] && [ "$nd" -eq 96 ] && [ "$tb" -eq 0 ]; echo $? > $LOG/run83_render.exit ;;
renderobs)
  rm -f $LOG/run83_renderobs.exit $LOG/run83_renderobs.jsonl $LOG/run83_renderobs.err
  for s in goal long object spatial; do for t in 0 1 2 3; do for l in I II; do echo "safelibero_$s:$t $l"; done; done; done > $LOG/run83_jobs_obs.txt
  one() { read -r T L <<< "$1"; NUM_STEPS_WAIT=20 SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero \
      SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config python main/render_vis83.py --family sl --hide obstacle \
      --task $T --split $L --idx 0-2 --states main/sl_states/dev16_rule7 --out main/vis83/devobs 2>>$LOG/run83_renderobs.err \
      | grep '^{' >> $LOG/run83_renderobs.jsonl; }
  export -f one; export LOG
  xargs -d '\n' -P $NP -I{} bash -c 'one "$1"' _ {} < $LOG/run83_jobs_obs.txt
  n=$(wc -l < $LOG/run83_renderobs.jsonl); tb=$(grep -c '^Traceback' $LOG/run83_renderobs.err); echo "obs=$n tracebacks=$tb"
  [ "$n" -eq 96 ] && [ "$tb" -eq 0 ]; echo $? > $LOG/run83_renderobs.exit ;;
addstates)   # suppl. 2: 2 new own states (seeds 90000 + ...) for each of the 24 tasks with negatives, rendered as ep05 / ep06
  rm -f $LOG/run83_addstates.exit $LOG/run83_render_stdx.jsonl $LOG/run83_addstates.err
  X=~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/vis83x
  T24="libero_object:0 libero_object:1 libero_object:2 libero_object:3 libero_object:4 libero_object:5 libero_object:6 libero_object:7 libero_object:8 libero_object:9 libero_goal:1 libero_goal:2 libero_goal:3 libero_goal:4 libero_goal:5 libero_goal:6 libero_goal:8 libero_goal:9 libero_10:0 libero_10:1 libero_10:4 libero_10:5 libero_10:6 libero_10:7"
  one() { T=$1; ( cd ~/slocal1/Hoki/occ_vla/next_hidden_std && NUM_STEPS_WAIT=10 python main/make_std_states.py --task $T --base 90000 --keep 2 --out $X \
      2>>~/slocal1/Hoki/occ_vla/next_hidden_v81/$LOG/run83_addstates.err | grep -c "^{" >/dev/null ) && \
    NUM_STEPS_WAIT=10 python main/render_vis83.py --family std --task $T --idx 0-1 --ep-offset 5 --states $X --out main/vis83/std \
      2>>$LOG/run83_addstates.err | grep "^{" >> $LOG/run83_render_stdx.jsonl; }
  export -f one; export LOG X
  printf "%s\n" $T24 | xargs -P $NP -I{} bash -c 'one "$1"' _ {}
  n=$(wc -l < $LOG/run83_render_stdx.jsonl); tb=$(grep -c "^Traceback" $LOG/run83_addstates.err); echo "stdx=$n tracebacks=$tb"
  [ "$n" -eq 48 ] && [ "$tb" -eq 0 ]; echo $? > $LOG/run83_addstates.exit ;;
esac
