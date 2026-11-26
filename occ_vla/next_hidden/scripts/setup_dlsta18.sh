#!/usr/bin/env bash
# Hinton side (2026-11-26, PREREG (18)): copy what a pi0.5 closed-loop run needs to dlsta (same paths via a symlink).
set -e
S=/home/ubuntu/slocal1; D=dlsta
ssh $D 'mkdir -p ~/local/slocal1/third_party ~/local/slocal1/Hoki/occ_vla ~/.cache ~/.local/share/uv && ln -sfn ~/local/slocal1 /home/ubuntu/slocal1'
for x in openpi .venv_oft LIBERO libero_config syslibs stowsafe_kit_v4 stowsafe_kit_v5 openpi_client_site openvla-oft stowsafe_env.sh; do
  rsync -a $S/third_party/$x $D:/home/ubuntu/local/slocal1/third_party/
done
rsync -a --exclude main/runs --exclude main/data14 --exclude main/data16 --exclude main/data17 --exclude results \
  $S/Hoki/occ_vla/next_hidden $D:/home/ubuntu/local/slocal1/Hoki/occ_vla/
ssh $D 'mkdir -p ~/local/slocal1/Hoki/occ_vla/next_hidden/main/runs ~/local/slocal1/Hoki/occ_vla/next_hidden/results/logs'
rsync -a ~/.cache/openpi $D:/home/ubuntu/.cache/
rsync -a ~/.local/share/uv/python $D:/home/ubuntu/.local/share/uv/
echo SETUP18_DONE
