#!/usr/bin/env bash
# PREREG (42) addendum 11 (Hinton CPU). mode H = scripted GT up to open:pinch, actions saved (OCC_STOP_AT_PINCH, same flags as
# h10_run.sh) for main/k42_handover.py --save-states. mode FS = scripted take+place from the saved post-open states
# (scripts/scripted_expert.py --from-state). Range of h11 state indices: FROM..TO-1 (stage 0: 0 10; stage 1: 10 70).
mode=${1:?H|FS}; FROM=${2:?}; TO=${3:?}; OFFS=${OFFS:-0}   # FS: which saved time points (offsets after t_open), e.g. "0 50 150"
case $mode in H|FS) ;; *) echo "bad mode: $mode"; exit 1;; esac
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
[ $mode = H ] && export OCC_STOP_AT_PINCH=1
O=results/k42; export O mode
FLAGS="--place gentle --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat"
export FLAGS
h1() {  # label state offset
  lab=$1; k=$2; off=$3
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  if [ $mode = H ]; then
    out=$O/h11/H/gt/$lab; mkdir -p $out; { [ -f $out/state$k.done ] || [ -f $out/state$k.fail ]; } && return 0
    OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/h11/$lab.npz --state $k --bar-dy $bd $FLAGS --out $out \
      > $O/logs/h11_H_${lab}_s$k.log 2>&1 && touch $out/state$k.done || touch $out/state$k.fail
  else
    ds=$O/h11/H/gt/$lab/state${k}_ho_dstates.npz; [ -f $ds ] || return 0
    idx=$(python -c "import numpy as np,sys; o=list(np.load('$ds')['offsets']); print(o.index($off) if $off in o else -1)")
    [ "$idx" -ge 0 ] || return 0
    out=$O/h11/FS/off$off/$lab; mkdir -p $out; { [ -f $out/state$k.done ] || [ -f $out/state$k.fail ]; } && return 0
    OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/h11/$lab.npz --state $k --bar-dy $bd $FLAGS \
      --from-state $ds --from-idx $idx --widen-deg 92 --tag "" --record --out $out \
      > $O/logs/h11_FS_off${off}_${lab}_s$k.log 2>&1 && touch $out/state$k.done || touch $out/state$k.fail
  fi
  return 0
}
export -f h1
for lab in lower upper; do for k in $(seq $FROM $((TO-1))); do for off in $([ $mode = H ] && echo 0 || echo $OFFS); do
  echo "$lab $k $off"; done; done; done | xargs -P ${P:-12} -L 1 bash -c 'h1 "$0" "$1" "$2"'
echo DONE > $O/h11/${mode}_${FROM}_${TO}.done
