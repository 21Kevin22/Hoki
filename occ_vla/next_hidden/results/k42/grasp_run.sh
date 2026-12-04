#!/usr/bin/env bash
# PREREG (42) addendum 7 item 5: T1-grasp expert runs (Hinton CPU). Reads grasp/<split>/jobs.txt from main/k42_grasp.py.
# Same expert settings as the stage-2 opened runs; only bar0 is replaced by the pointed handle (--bar-override).
sp=${1:?split}
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_OPEN_ONLY=1
O=results/k42; export O
g1() {  # split label state cond xyz
  sp=$1; lab=$2; k=$3; c=$4; xyz=$5
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  out=$O/grasp/$sp/$c/$lab; mkdir -p $out; [ -f $out/state$k.done ] && return 0
  OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/$sp/$lab.npz --state $k --place gentle --bar-dy $bd \
    --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat \
    --bar-override=$xyz --out $out > $O/logs/grasp_${sp}_${c}_${lab}_s$k.log 2>&1 && touch $out/state$k.done
  return 0
}
export -f g1
xargs -P 16 -L 1 bash -c 'g1 "$0" "$1" "$2" "$3" "$4"' < $O/grasp/$sp/jobs.txt
echo DONE > $O/grasp/$sp/run.done
