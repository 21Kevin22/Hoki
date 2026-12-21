#!/bin/bash
# PREREG (85) §2.4: one YOLOv8s-seg run, (73) settings. bash main/train85.sh <name: M|A-merge|A-std|L-out> <gpu>
# data: main/yolo85/data_<name>/data.yaml (train85_data.py). Output main/yolo85/<name>/weights/best.pt. Copy next_hidden_v81 on dlsta.
N=$1; G=$2; V=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v81; mkdir -p $V/results/logs; cd $V/main/yolo85
cp -n /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v73/main/yolo73/yolov8s-seg.pt . ; md5sum yolov8s-seg.pt > $V/results/logs/train85_$N.md5
CUDA_VISIBLE_DEVICES=$G /home/ubuntu/slocal1/third_party/.venv_yolo/bin/python -c "
from ultralytics import YOLO
m = YOLO(\"yolov8s-seg.pt\")
m.train(data=\"$V/main/yolo85/data_$N/data.yaml\", imgsz=256, epochs=100, batch=32, seed=0, fliplr=0.0, device=0, workers=8,
        project=\"$V/main/yolo85\", name=\"$N\", exist_ok=False, deterministic=True)
" > $V/results/logs/train85_$N.log 2>&1
echo $? > $V/results/logs/train85_$N.exit
