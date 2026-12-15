#!/usr/bin/env bash
set -euo pipefail

# Run from the CBraMod repository root
cd "$(dirname "$0")/.."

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
    --command -- bash -c "
        set -e
        set -o pipefail
        umask 077
        cd $PROJECT_DIR

        test -d $DATA_DIR/train
        test -d $DATA_DIR/val
        test -d $DATA_DIR/test
        test -f pretrained_weights/pretrained_weights.pth

        mkdir -p $MODEL_DIR

        echo Starting Run 01 baseline training

        python -u -m finetuning.finetune_main_rcp \
            --downstream_dataset CHB-MIT \
            --datasets_dir $DATA_DIR \
            --foundation_dir pretrained_weights/pretrained_weights.pth \
            --model_dir $MODEL_DIR \
            --cuda 0 \
            --epochs 50 \
            --batch_size 64 \
            --num_workers 4 \
            --clip_value 1 \
            --dropout 0.1 \
            --num_of_classes 2 \
            --lr 0.0001 \
            --weight_decay 0.05 \
            --optimizer AdamW \
            --classifier all_patch_reps \
            --seed 3407 \
            2>&1 | tee -a $MODEL_DIR/training.log
    "
