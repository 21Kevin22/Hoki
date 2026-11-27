#!/usr/bin/env bash
# PREREG (23) gate 0 prep, ON dlsta: base model + LIBERO-10 training demos (RLDS, not evaluation init states).
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("openvla/openvla-7b"); print("base", p)
d = snapshot_download("openvla/modified_libero_rlds", repo_type="dataset", allow_patterns=["libero_10_no_noops/*"],
                      local_dir="/home/ubuntu/local/slocal1/data/rlds"); print("data", d)
PY
du -sh /home/ubuntu/local/slocal1/data/rlds/libero_10_no_noops
echo GATE0_DL_DONE
