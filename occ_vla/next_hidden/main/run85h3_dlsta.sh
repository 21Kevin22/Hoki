#!/usr/bin/env bash
# PREREG (85) suppl. 4 §3.3 (H3) on dlsta (copy next_hidden_v81): G78 g85main 100 states (dr_top 50, dr_mid 50), as stage 1:
# pass A = UNIN + NONE with the stock servers, pass B = UNIS with the guided servers (main/uni85_dlsta.sh, unchanged).
#   QGPU=<g> OGPU=<g> TGPU=<g> bash main/run85h3_dlsta.sh        -> main/runs/uni85_main, results/logs/run85h3.done
set -u
V=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v81; cd $V; LOG=$V/results/logs
export QGPU=${QGPU:?} OGPU=${OGPU:?} TGPU=${TGPU:?} CKPT=$V/checkpoints78/recover2/5000
OUT=main/runs/uni85_main; [ -e $OUT ] && { echo "$OUT exists" > $LOG/run85h3.done; exit 1; }
R="0-19 20-39 40-59 60-79 80-99"
TAG=mA GUIDED=0 bash main/uni85_dlsta.sh $OUT g85main $(for r in $R; do echo UNIN:$r NONE:$r; done); a=$(cat $LOG/uni85_mA.exit)
TAG=mB GUIDED=1 bash main/uni85_dlsta.sh $OUT g85main $(for r in $R; do echo UNIS:$r; done); b=$(cat $LOG/uni85_mB.exit)
echo "A=$a B=$b n=$(find $OUT -name "[0-9]*.json" | wc -l)" > $LOG/run85h3.done
