#!/usr/bin/env bash
# PREREG (42) addendum 10: scripted runs on Hinton CPU. mode S = open with the pointed bar0 (OCC_OPEN_ONLY); mode H = stop
# after open:pinch and save the actions (OCC_STOP_AT_PINCH) for main/k42_handover.py. Same flags as h9_run.sh; states h10.
mode=${1:?S|H}
case $mode in S|H) ;; *) echo "bad mode: $mode (S or H)"; exit 1;; esac
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
[ $mode = S ] && export OCC_OPEN_ONLY=1 || export OCC_STOP_AT_PINCH=1
O=results/k42; export O mode
h1() {  # label state cond xyz
  lab=$1; k=$2; c=$3; xyz=$4
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  out=$O/h10/$mode/$c/$lab; mkdir -p $out; { [ -f $out/state$k.done ] || [ -f $out/state$k.fail ]; } && return 0
  ov=""; [ "$xyz" != none ] && ov="--bar-override=$xyz"
  OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/h10/$lab.npz --state $k --place gentle --bar-dy $bd \
    --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat \
    $ov --out $out > $O/logs/h10_${mode}_${c}_${lab}_s$k.log 2>&1 && touch $out/state$k.done || touch $out/state$k.fail
  return 0
}
export -f h1
xargs -P ${P:-12} -L 1 bash -c 'h1 "$0" "$1" "$2" "$3"' < $O/h10/jobs_$mode.txt
echo DONE > $O/h10/$mode.done
