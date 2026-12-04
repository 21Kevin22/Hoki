#!/usr/bin/env bash
# Videos only (not part of any preregistered analysis): rerun selected dev T1-grasp cases with --record into grasp_video/.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_OPEN_ONLY=1
O=results/k42; export O
v1() { lab=$1; k=$2; c=$3; xyz=$4
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  out=$O/grasp_video/$c/$lab; mkdir -p $out
  ov=$([ "$c" = gt ] && echo "" || echo "--bar-override=$xyz")
  OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/dev/$lab.npz --state $k --place gentle --bar-dy $bd \
    --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat \
    $ov --record --out $out > $O/logs/gvid_${c}_${lab}_s$k.log 2>&1 && touch $out/state$k.done
}
export -f v1
{ echo "lower 0 gt x"; echo "lower 3 gt x"; grep -E "^dev lower (0|3) " $O/grasp/dev/jobs.txt | cut -d' ' -f2-; } | xargs -P 10 -L 1 bash -c 'v1 "$0" "$1" "$2" "$3"'
echo DONE > $O/grasp_video/run.done
