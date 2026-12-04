#!/usr/bin/env bash
# PREREG (42) addendum 7 item 8: extra test hidden states (lower 8900-9099, upper 9100-9299), 10-seed blocks, every seed tried.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_VISIBLE=0
O=results/k42; export O
jobx() { lab=$1; s=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); out=$O/init/testx/$lab/s$s
  [ -f $out/done ] && return 0
  OCC_MW=$mw python scripts/build_init_states.py --n 10 --max-tries 10 --seed-start $s --out $out > $O/logs/buildx_${lab}_$s.log 2>&1 && touch $out/done; }
export -f jobx
{ for s in $(seq 8900 10 9090); do echo "lower $s"; done; for s in $(seq 9100 10 9290); do echo "upper $s"; done; } | xargs -P 10 -L 1 bash -c 'jobx "$0" "$1"'
echo DONE > $O/build_x.done
