#!/usr/bin/env bash
# PREREG (84) stage 0 on dlsta (copy next_hidden_v81). Own states only, never the official init states. No policy, no Qwen.
#   GPU=<n> NP=<jobs> bash main/run84_dlsta.sh render  -> the (83) states again with --det-out: main/vis84/{std,dev,devobs}/ (224 pngs,
#       compared with main/vis83/ by 'same') and the detector input main/vis84/det/ (front 256 raw[::-1] + instruction npz).
#       results/logs/run84_render_{std,stdx,dev,devobs}.jsonl, run84_render.exit (0 = 200 + 48 + 96 + 96 lines, no traceback).
#   GPU=<n> bash main/run84_dlsta.sh same    -> results/logs/run84_same.json: 224 pngs of vis84 vs vis83, per file equal or not.
#   GPU=<n> bash main/run84_dlsta.sh detect  -> roles71.py map + infer (the (73) weights, conf 0.25) on main/vis84/det (and the G78
#       frames copied into it) -> main/vis84/roles/{phrase2class.json, det/*.npz, det71.json}, run84_detect.exit.
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden_v81; LOG=results/logs; mkdir -p $LOG
GPU=${GPU:?GPU}; NP=${NP:-4}; WHAT=${1:?render}
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU \
       CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
STD_ST=~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/all40; X=~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/vis83x
SLE="SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config"
D=main/vis84
case $WHAT in
render)
  rm -rf $D/std $D/dev $D/devobs $D/det; rm -f $LOG/run84_render*.jsonl $LOG/run84_render.exit $LOG/run84_render.err
  { for s in spatial object goal 10; do for t in $(seq 0 9); do echo "std libero_$s:$t 0-4 0"; done; done
    for t in object:0 object:1 object:2 object:3 object:4 object:5 object:6 object:7 object:8 object:9 goal:1 goal:2 goal:3 goal:4 goal:5 goal:6 goal:8 goal:9 10:0 10:1 10:4 10:5 10:6 10:7; do
      echo "stdx libero_$t 0-1 5"; done
    for h in dev devobs; do for s in goal long object spatial; do for t in 0 1 2 3; do for l in I II; do echo "$h safelibero_$s:$t $l"; done; done; done; done
  } > $LOG/run84_jobs.txt
  one() {
    read -r F T A B <<< "$1"
    case $F in
      std)  NUM_STEPS_WAIT=10 python main/render_vis83.py --family std --task $T --idx $A --ep-offset $B --states $STD_ST --out $D/std --det-out $D/det ;;
      stdx) NUM_STEPS_WAIT=10 python main/render_vis83.py --family std --task $T --idx $A --ep-offset $B --states $X --out $D/std --det-out $D/det ;;
      dev)  env NUM_STEPS_WAIT=20 $SLE python main/render_vis83.py --family sl --task $T --split $A --idx 0-2 --states main/sl_states/dev16_rule7 --out $D/dev --det-out $D/det ;;
      devobs) env NUM_STEPS_WAIT=20 $SLE python main/render_vis83.py --family sl --hide obstacle --task $T --split $A --idx 0-2 --states main/sl_states/dev16_rule7 --out $D/devobs --det-out $D/det ;;
    esac 2>>$LOG/run84_render.err | grep '^{' >> $LOG/run84_render_$F.jsonl
  }
  export -f one; export LOG STD_ST X SLE D
  xargs -d '\n' -P $NP -I{} bash -c 'one "$1"' _ {} < $LOG/run84_jobs.txt
  c() { wc -l < $LOG/run84_render_$1.jsonl; }; tb=$(grep -c '^Traceback' $LOG/run84_render.err)
  echo "std=$(c std) stdx=$(c stdx) dev=$(c dev) devobs=$(c devobs) tracebacks=$tb" | tee $LOG/run84_render_counts.txt
  [ "$(c std)" -eq 200 ] && [ "$(c stdx)" -eq 48 ] && [ "$(c dev)" -eq 96 ] && [ "$(c devobs)" -eq 96 ] && [ "$tb" -eq 0 ]; echo $? > $LOG/run84_render.exit ;;
same)
  python - <<'PY' > $LOG/run84_same.json
import glob, hashlib, json, os
h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
r = {}
for p in sorted(glob.glob("main/vis84/*/*.png")):
    if "/det/" in p: continue
    q = p.replace("main/vis84/", "main/vis83/")
    r[p] = (h(p) == h(q)) if os.path.exists(q) else None
print(json.dumps(dict(n=len(r), equal=sum(v is True for v in r.values()), differ=[k for k, v in r.items() if v is False],
                      missing=[k for k, v in r.items() if v is None]), indent=1))
PY
  head -c 400 $LOG/run84_same.json; echo ;;
detect)
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python; RO=$D/roles; mkdir -p $RO
  cp results/k73/class_labels.json $RO/class_labels.json
  ( $Y main/roles71.py map --frames $D/det --data ../next_hidden_v73/main/yolo73/data/data73.json --out $RO > $LOG/run84_map.log \
    && $Y main/roles71.py infer --frames $D/det --weights ../next_hidden_v73/main/yolo73/train/weights/best.pt --out $RO > $LOG/run84_infer.log ) 2> $LOG/run84_detect.err
  r=$?; md5sum ../next_hidden_v73/main/yolo73/train/weights/best.pt >> $LOG/run84_detect.err; n=$(ls $RO/det | wc -l); echo "exit=$r det=$n"; echo $r > $LOG/run84_detect.exit ;;
esac
