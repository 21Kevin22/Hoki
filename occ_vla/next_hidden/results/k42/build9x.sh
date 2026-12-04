#!/usr/bin/env bash
# PREREG (42) addendum 9 (code-review fix): build9.sh rendered the closed images without --extras-only, so the
# <tag>_extras.npz (body masks, depth_raw, world2pix) needed by main/k42_h9.py points are missing. Same pass as stage3.sh.
set -o pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_VISIBLE=0
O=results/k42; export O
[ -f $O/build9.done ] || { echo "build9 not done"; exit 1; }
for lab in lower upper; do echo "h9 $lab"; done | xargs -P 2 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed --extras-only > $O/logs/extras_$0_$1.log 2>&1' || { echo "BUILD9X STOP" | tee -a $O/build9.err; exit 1; }
n=$(ls $O/img/h9/closed/*_extras.npz | wc -l); [ "$n" = 40 ] || { echo "BUILD9X STOP: $n extras (want 40)" | tee -a $O/build9.err; exit 1; }
echo DONE > $O/build9x.done
