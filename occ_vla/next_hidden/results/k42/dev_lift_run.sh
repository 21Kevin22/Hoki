#!/usr/bin/env bash
# (42) dev-only exploration (Kevin 2026-12-04), Hinton CPU. Same expert flags as h9_run.sh, DEV states only.
# mode S = scripted open-only with the pointed bar0; mode pre|insert|pinch = stop before/at the pinch and save the actions for
# main/k42_handover.py --split dev --root results/k42/dev_lift/<mode>.  Jobs: dev_lift/jobs_<S|H>.txt "label state cond xyz|none".
mode=${1:?S|pre|insert|pinch}
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
case $mode in S) export OCC_OPEN_ONLY=1; J=S;; pre|insert) export OCC_STOP_AT=$mode; J=H;; pinch) export OCC_STOP_AT_PINCH=1; J=H;; *) exit 1;; esac
O=results/k42; G=$O/dev_lift; export O G mode
h1() {
  lab=$1; k=$2; c=$3; xyz=$4
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  sub=$([ $mode = S ] && echo S || echo $mode/H); out=$G/$sub/$c/$lab; mkdir -p $out
  { [ -f $out/state$k.done ] || [ -f $out/state$k.fail ]; } && return 0
  ov=""; [ "$xyz" != none ] && ov="--bar-override=$xyz"
  OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/dev/$lab.npz --state $k --place gentle --bar-dy $bd \
    --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat \
    $ov --out $out > $G/logs/${mode}_${c}_${lab}_s$k.log 2>&1 && touch $out/state$k.done || touch $out/state$k.fail
  return 0
}
export -f h1
mkdir -p $G/logs
xargs -P ${P:-12} -L 1 bash -c 'h1 "$0" "$1" "$2" "$3"' < $G/jobs_$J.txt
echo DONE > $G/$mode.done
