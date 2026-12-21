#!/bin/bash
# PREREG (85) suppl. 4 §3: main-run states. SafeLIBERO 32 x 10 (base 800000, stride 1000, tries 300) and G78 100 (base 958000,
# dr_top 50 + dr_mid 50, tries 99). CPU + EGL on GPU $GPU, NP jobs at once. Never overwrites. No official states.
cd ~/slocal1/Hoki/occ_vla/next_hidden_v81; export LOG=results/logs
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${GPU:?GPU} \
       CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export SLE="SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config"
test -e main/sl_states/main85 && { echo "main85 exists"; exit 2; }
test -e main/init_states_hidden/g85main.npz && { echo "g85main exists"; exit 2; }
K32() { for s in goal long object spatial; do for t in 0 1 2 3; do for l in I II; do echo "safelibero_$s:$t:$l"; done; done; done; }
{ K32 | sed "s/^/sl /"; echo "g78 x"; } > $LOG/st85main_jobs.txt
one() {
  read -r F T <<< "$1"
  case $F in
    sl)  env $SLE python main/make_sl_states.py --base 800000 --stride 1000 --tries 300 --keep 10 --only $T --out main/sl_states/main85 ;;
    g78) python main/states78.py --out g85main --base 958000 --n 50 --places dr_top,dr_mid --tries 99 --img 0 ;;
  esac > $LOG/st85main_${F}_${T//:/_}.log 2>&1; echo $? > $LOG/st85main_${F}_${T//:/_}.exit
}
export -f one
xargs -d "\n" -P ${NP:-8} -I{} bash -c "one \"\$1\"" _ {} < $LOG/st85main_jobs.txt
echo done > $LOG/st85main.done
