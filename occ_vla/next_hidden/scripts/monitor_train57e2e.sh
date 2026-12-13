#!/usr/bin/env bash
# (57) add. 2 FT57 training watchdog (dlsta), copy of monitor_train.sh with its own STOP flag: every 60 s log per-GPU memory / util / temperature / power / throttle reasons and
# host memory; write results/STOP_TRAIN57E2E (and say why) when GPU or host memory > 95 % or a GPU reaches 88 C.
# It does not kill anything itself; the launcher stops training when the flag appears.
LOG=${1:-results/logs/monitor_train35.log}; GPUS=${2:-0}; STOP=$(dirname "$LOG")/../STOP_TRAIN57E2E   # only OUR GPUs (others' jobs must not stop us)
while true; do
  ts=$(date -Is)
  nvidia-smi -i $GPUS --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader,nounits \
    | while IFS=, read -r i u t g tc p th; do
        echo "$ts gpu$i used=${u// /}MiB total=${t// /}MiB util=${g// /}% temp=${tc// /}C power=${p// /}W throttle=${th// /}" >> "$LOG"
        [ $(( ${u// /} * 100 / ${t// /} )) -gt 95 ] && echo "$ts gpu$i mem>95%" >> "$STOP"
        [ "${tc// /}" -ge 88 ] && echo "$ts gpu$i temp ${tc// /}C" >> "$STOP"
      done
  free -m | awk -v ts="$ts" -v stop="$STOP" '/Mem:/{p=int($3*100/$2); print ts" host_mem used="$3"MiB total="$2"MiB ("p"%)"; if (p>95) print ts" host mem>95%" >> stop}' >> "$LOG"
  sleep 60
done
