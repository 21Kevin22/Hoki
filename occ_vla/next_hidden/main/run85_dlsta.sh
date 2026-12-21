#!/usr/bin/env bash
# PREREG (85) stage 0 on dlsta (copy next_hidden_v81). Own states only, never the official init states, no policy, no Qwen.
#   NP=<jobs> GPU=<n> bash main/run85_dlsta.sh states  -> std train85 (40 x 25, base 100000), std vis85fresh (40 x 4, base 110000),
#        SafeLIBERO vis85fresh (32 x 3, base 700000, stride 1000, tries 300), G78 g85fresh (dr_top 20 + dr_mid 20, base 956000).
#   NP=<jobs> GPU=<n> bash main/run85_dlsta.sh render  -> train85 renders (render_std.py default + --seg -> main/step20_85/train85_std),
#        fresh std / SafeLIBERO (render_vis83.py --det-out -> main/vis85/{std,dev}, main/vis85/det), G78 (g85_items.py -> main/vis85/det).
# Each step writes results/logs/run85_<step>.exit (0 = all counts as planned, no traceback) and run85_<step>_counts.txt.
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden_v81; LOG=results/logs; mkdir -p $LOG
GPU=${GPU:-2}; GA=${GA:-1}; GB=${GB:-2}; NP=${NP:-6}; WHAT=${1:?step}
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU \
       CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
STD=~/slocal1/Hoki/occ_vla/next_hidden_std; TR=$STD/main/std_states/train85; FR=$STD/main/std_states/vis85fresh
SLE="SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config"
D=main/vis85
T40() { for s in spatial object goal 10; do for t in $(seq 0 9); do echo "libero_$s:$t"; done; done; }
K32() { for s in goal long object spatial; do for t in 0 1 2 3; do for l in I II; do echo "safelibero_$s:$t:$l"; done; done; done; }
export LOG STD TR FR SLE D
case $WHAT in
states)
  rm -f $LOG/run85_states.exit $LOG/run85_states*.err
  { T40 | sed 's/^/std_train /'; T40 | sed 's/^/std_fresh /'; K32 | sed 's/^/sl_fresh /'; echo "g78 x"; } > $LOG/run85_states_jobs.txt
  one() {
    read -r F T <<< "$1"
    case $F in
      std_train) ( cd $STD && NUM_STEPS_WAIT=10 python main/make_std_states.py --task $T --base 100000 --keep 25 --out $TR ) ;;
      std_fresh) ( cd $STD && NUM_STEPS_WAIT=10 python main/make_std_states.py --task $T --base 110000 --keep 4 --out $FR ) ;;
      sl_fresh)  env $SLE python main/make_sl_states.py --base 700000 --stride 1000 --tries 300 --keep 3 --only $T --out main/sl_states/vis85fresh ;;
      g78)       python main/states78.py --out g85fresh --base 956000 --n 20 --places dr_top,dr_mid --tries 30 --img 0 ;;
    esac > $LOG/run85_states_${F}_${T//:/_}.log 2>> $LOG/run85_states_$F.err
  }
  export -f one
  xargs -d '\n' -P $NP -I{} bash -c 'one "$1"' _ {} < $LOG/run85_states_jobs.txt
  python - <<'PY' | tee $LOG/run85_states_counts.txt
import glob, json, os, numpy as np
e = os.path.expanduser
c = lambda d: {os.path.basename(p)[:-4]: len(np.load(p)["states"]) for p in sorted(glob.glob(e(d) + "/*.npz"))}
tr, fr = c("~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/train85"), c("~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/vis85fresh")
sl = c("main/sl_states/vis85fresh"); g = np.load("main/init_states_hidden/g85fresh.npz")
r = dict(train85=sum(tr.values()), train85_tasks=len(tr), train85_short={k: v for k, v in tr.items() if v < 25},
         fresh_std=sum(fr.values()), fresh_std_short={k: v for k, v in fr.items() if v < 4},
         fresh_sl=sum(sl.values()), fresh_sl_short={k: v for k, v in sl.items() if v < 3},
         g78=len(g["states"]), g78_places={p: int((g["place"] == p).sum()) for p in ("dr_top", "dr_mid")})
print(json.dumps(r))
ok = r["train85"] == 1000 and r["fresh_std"] == 160 and r["fresh_sl"] == 96 and r["g78"] == 40
open("results/logs/run85_states.exit", "w").write("0\n" if ok else "1\n")
PY
  ;;
render)
  rm -rf $D $LOG/run85_render*.jsonl main/step20_85; rm -f $LOG/run85_render.exit $LOG/run85_render.err
  { T40 | sed 's/^/train /'; T40 | sed 's/^/trainseg /'; T40 | sed 's/^/std /'; K32 | sed 's/^/sl /'; echo "g78 x"; } > $LOG/run85_render_jobs.txt
  one() {
    read -r F T <<< "$1"
    case $F in
      train)    NUM_STEPS_WAIT=10 python main/render_std.py --task $T --idx 0-24 --states $TR --out main/step20_85/train85_std ;;
      trainseg) NUM_STEPS_WAIT=10 python main/render_std.py --task $T --idx 0-24 --states $TR --out main/step20_85/train85_std --seg ;;
      std)      NUM_STEPS_WAIT=10 python main/render_vis83.py --family std --task $T --idx 0-3 --states $FR --out $D/std --det-out $D/det ;;
      sl)       IFS=: read -r S K L <<< "$T"; env NUM_STEPS_WAIT=20 $SLE python main/render_vis83.py --family sl --task $S:$K --split $L --idx 0-2 \
                  --states main/sl_states/vis85fresh --out $D/dev --det-out $D/det ;;
      g78)      python main/g85_items.py g85fresh $D/det ;;
    esac 2>>$LOG/run85_render.err | grep '^{' >> $LOG/run85_render_$F.jsonl
  }
  export -f one
  xargs -d '\n' -P $NP -I{} bash -c 'one "$1"' _ {} < $LOG/run85_render_jobs.txt
  c() { cat $LOG/run85_render_$1.jsonl 2>/dev/null | wc -l; }; tb=$(grep -c '^Traceback' $LOG/run85_render.err)
  echo "train=$(c train) trainseg=$(c trainseg) std=$(c std) sl=$(c sl) g78=$(c g78) tracebacks=$tb" | tee $LOG/run85_render_counts.txt
  [ "$(c train)" -eq 1000 ] && [ "$(c trainseg)" -eq 1000 ] && [ "$(c std)" -eq 160 ] && [ "$(c sl)" -eq 96 ] && [ "$(c g78)" -eq 40 ] && [ "$tb" -eq 0 ]
  echo $? > $LOG/run85_render.exit ;;
data)   # §2.3: the 4 training sets, label tables, label sheets (CPU, .venv_yolo). Stops before training (exit file).
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python; T71=../next_hidden_v73/main/step20_71/train71; T85=main/step20_85/train85_std
  rm -rf main/yolo85/data_*; mkdir -p main/yolo85 results/k85; rm -f $LOG/run85_data.exit
  ( $Y main/train85_data.py --frames $T71 $T85 --merge results/k85/merge85.json --out main/yolo85/data_M \
    && $Y main/train85_data.py --frames $T71 --merge results/k85/merge85.json --out main/yolo85/data_A-merge \
    && $Y main/train85_data.py --frames $T71 $T85 --out main/yolo85/data_A-std \
    && $Y main/train85_data.py --frames $T71 $T85 --merge results/k85/merge85.json --exclude SL_STD_10_ --out main/yolo85/data_L-out \
    && for N in M A-merge A-std L-out; do $Y main/labels85.py main/yolo85/data_$N/data85.json results/k73/class_labels.json main/yolo85/data_$N/class_labels.json; done \
    && $Y main/qa85_labels.py main/yolo85/data_M results/k85/qa85 ) > $LOG/run85_data.log 2>&1
  echo $? | tee $LOG/run85_data.exit ;;
train)  # §2.4: GPU A runs M then A-std, GPU B runs A-merge then L-out (one run per GPU at a time)
  rm -f $LOG/run85_train.exit
  ( bash main/train85.sh M $GA && bash main/train85.sh A-std $GA ) & PA=$!
  ( bash main/train85.sh A-merge $GB && bash main/train85.sh L-out $GB ) & PB=$!
  wait $PA; a=$?; wait $PB; b=$?
  r=0; for N in M A-merge A-std L-out; do [ "$(cat $LOG/train85_$N.exit 2>/dev/null)" = 0 ] && [ -e main/yolo85/$N/weights/best.pt ] || r=1; done
  echo $r | tee $LOG/run85_train.exit ;;
detect) # §3: map + infer85 (saved >= 0.05) for each detector on the fresh frames and the (84) frames
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python; rm -f $LOG/run85_detect.exit; r=0
  for N in M A-merge A-std L-out; do for W in fresh:main/vis85/det old:main/vis84/det; do
    K=${W%%:*}; F=${W#*:}; RO=main/roles85/$N/$K; rm -rf $RO; mkdir -p $RO; cp main/yolo85/data_$N/class_labels.json $RO/
    $Y main/roles71.py map --frames $F --data main/yolo85/data_$N/data85.json --out $RO > $LOG/run85_map_${N}_$K.log 2>&1 \
      && CUDA_VISIBLE_DEVICES=$GPU $Y main/infer85.py --frames $F --weights main/yolo85/$N/weights/best.pt --out $RO > $LOG/run85_infer_${N}_$K.log 2>&1 || r=1
  done; done
  md5sum main/yolo85/*/weights/best.pt > $LOG/run85_weights.md5
  echo $r | tee $LOG/run85_detect.exit ;;
esac
