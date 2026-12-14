#!/usr/bin/env bash
# PREREG (57) add. 2 stage 1 (runs on Hinton as the relay): wait for the FT57 1500-step checkpoint on dlsta, copy params + assets
# via Hinton to adam, serve it on adam GPU 2 (serve57e2e.py) and run the 20 dev states cheese53c_dev with the goal prompt only
# (run_cheese57e.py --cond NONE = pi0.5 alone, "put the cream cheese on the plate", 1,000 steps), 5 client processes.
# Writes results/logs/stage1_ft57.exit on Hinton; runs in adam:next_hidden_p47/main/runs/ft57_stage1_1500.
set -uo pipefail
NH=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden; L=$NH/results/logs; STEP=${STEP:-1500}
CK=checkpoints57e2e/pi05_libero_cheese57e2e_lora/ft57/$STEP
until ssh dlsta "test -f ~/slocal1/Hoki/occ_vla/next_hidden/$CK/_CHECKPOINT_METADATA && test -d ~/slocal1/Hoki/occ_vla/next_hidden/$CK/params"; do sleep 300; done
sleep 120   # let the checkpoint finish writing
mkdir -p $NH/$CK
rsync -a dlsta:slocal1/Hoki/occ_vla/next_hidden/$CK/{params,assets,_CHECKPOINT_METADATA} $NH/$CK/ || { echo "copy dlsta failed" > $L/stage1_ft57.exit; exit 1; }
ssh adam "mkdir -p ~/slocal1/Hoki/occ_vla/next_hidden_p47/$CK"
rsync -a $NH/$CK/ adam:slocal1/Hoki/occ_vla/next_hidden_p47/$CK/ || { echo "copy adam failed" > $L/stage1_ft57.exit; exit 1; }
scp -q $NH/main/serve57e2e.py $NH/main/train35_ft57.py $NH/main/run_cheese57e.py adam:slocal1/Hoki/occ_vla/next_hidden_p47/main/
scp -q $NH/scripts/stage1_ft57_adam.sh adam:slocal1/Hoki/occ_vla/next_hidden_p47/results/logs/
ssh adam "cd ~/slocal1/Hoki/occ_vla/next_hidden_p47 && STEP=$STEP bash results/logs/stage1_ft57_adam.sh"; rc=$?
echo $rc > $L/stage1_ft57.exit
