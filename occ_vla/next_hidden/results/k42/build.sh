#!/usr/bin/env bash
# PREREG (42) addendum 6: knowledge-test init states (Hinton CPU). One job = up to 5 states from its own seed block.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
O=results/k42
job() {  # split label seed_start tries
  sp=$1; lab=$2; s=$3; t=$4; out=$O/init/$sp/$lab/s$s; [ -f $out/done ] && return
  case $lab in lower) mw=microwave_1; vis=0;; upper) mw=microwave_2; vis=0;; visible) mw=microwave_1; vis=1;; esac
  OCC_MW=$mw OCC_VISIBLE=$vis python scripts/build_init_states.py --n 5 --max-tries $t --seed-start $s --out $out > $O/logs/build_${sp}_${lab}_$s.log 2>&1 && touch $out/done
}
export -f job; export O
{ for lab in lower upper visible; do b=$(case $lab in lower) echo 8000;; upper) echo 8100;; visible) echo 8200;; esac)
    for i in 0 1; do echo "dev $lab $((b+i*20)) 20"; done; done
  for lab in lower upper; do b=$([ $lab = lower ] && echo 8500 || echo 8600)
    for i in 0 1 2 3 4; do echo "test $lab $((b+i*20)) 20"; done; done
  for i in $(seq 0 9); do echo "test visible $((8700+i*10)) 10"; done
} | xargs -P 13 -L 1 bash -c 'job "$0" "$1" "$2" "$3"'
echo DONE > $O/build.done
