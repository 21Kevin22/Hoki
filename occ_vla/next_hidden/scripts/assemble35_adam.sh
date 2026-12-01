#!/usr/bin/env bash
# (35) on adam: LIBERO training data (downloaded here from HF) hard-linked + the 50 repeat-0 microwave episodes built on dlsta
# (episodes 1693..1742, copied as-is), then finish_dataset35.py writes repeats 1..3 and the meta files (same as dlsta).
set -e
SRC=$HOME/.cache/huggingface/lerobot/physical-intelligence/libero; DST=$HOME/.cache/huggingface/lerobot/occvla/libero_microwave35
rm -rf "$DST"; mkdir -p "$DST/meta"
cd "$SRC"; find data -name '*.parquet' | while read -r p; do mkdir -p "$DST/$(dirname "$p")"; ln "$p" "$DST/$p"; done
cp "$SRC/meta/stats.json" "$DST/meta/"
mkdir -p "$DST/data/chunk-001"; cp ~/occ35_new_parquet/episode_*.parquet "$DST/data/chunk-001/"
cd /home/ubuntu/slocal1/third_party/openpi && .venv/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/scripts/finish_dataset35.py
