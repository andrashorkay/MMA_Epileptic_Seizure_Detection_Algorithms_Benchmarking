#!/usr/bin/env bash

set -euo pipefail

# Run from the CBraMod repository root
cd "$(dirname "$0")/.."

# Verify the modified Python files
python -m py_compile \
    datasets/chb_dataset.py \
    finetune_evaluator.py

# Encode the modified files for transfer
DATASET=$(base64 -w0 datasets/chb_dataset.py)
EVALUATOR=$(base64 -w0 finetune_evaluator.py)

# RCP paths
PROJECT_DIR="/mnt/home/seizure-benchmark/CBraMod"
DATA_DIR="/mnt/course-cs-433/scratch-g02/cbramod/chbmit_split"
MODEL_DIR="/mnt/home/seizure-benchmark/experiments/cbramod_chbmit_run01"

# Submit training job
runai submit cbramod-finetune \
    --project course-cs-433-horkay \
    --interactive \
    --gpu 1 \
    --cpu 4 \
    --cpu-limit 8 \
    --memory 16G \
    --memory-limit 32G \
    --image pytorch/pytorch:2.4.1-cuda12.4-cudnn9-devel \
    --run-as-uid 243269 \
    --run-as-gid 30257 \
    --supplemental-groups 90077,90178,90230,90279 \
    --existing-pvc claimname=home,path=/mnt/home \
    --existing-pvc claimname=course-cs-433-scratch-g02,path=/mnt/course-cs-433/scratch-g02 \
    --environment HOME=/mnt/home \
    --environment OMP_NUM_THREADS=1 \
    --environment MKL_NUM_THREADS=1 \
    --large-shm \
    --command -- bash -c "set -e; set -o pipefail; umask 077; cd $PROJECT_DIR; echo $DATASET | base64 -d > datasets/chb_dataset.py.tmp; echo $EVALUATOR | base64 -d > finetune_evaluator.py.tmp; test -s datasets/chb_dataset.py.tmp; test -s finetune_evaluator.py.tmp; python -m py_compile datasets/chb_dataset.py.tmp finetune_evaluator.py.tmp; mv datasets/chb_dataset.py.tmp datasets/chb_dataset.py; mv finetune_evaluator.py.tmp finetune_evaluator.py; mkdir -p $MODEL_DIR; df -h /mnt/home; python -u finetune_main_rcp.py --downstream_dataset CHB-MIT --datasets_dir $DATA_DIR --foundation_dir pretrained_weights/pretrained_weights.pth --model_dir $MODEL_DIR --cuda 0 --epochs 50 --batch_size 64 --num_workers 4 --lr 0.0001 --weight_decay 0.05 --optimizer AdamW --classifier all_patch_reps --seed 3407 2>&1 | tee -a $MODEL_DIR/training.log"
