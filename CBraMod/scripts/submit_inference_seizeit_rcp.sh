#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/mnt/home/seizure-benchmark/CBraMod"
DATASET_DIR="/mnt/course-cs-433/shared-ro/szcore/bids/seizeit"
EXPERIMENT_DIR="/mnt/home/seizure-benchmark/experiments/cbramod_chbmit_run01"

WEIGHTS="$EXPERIMENT_DIR/epoch19_acc_0.58757_pr_0.33552_roc_0.84132.pth"

OUTPUT_DIR="$EXPERIMENT_DIR/cross_dataset/seizeit_predictions"

runai submit cbramod-seizeit-inference \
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
    --existing-pvc claimname=course-cs-433-shared-ro,path=/mnt/course-cs-433/shared-ro \
    --environment HOME=/mnt/home \
    --environment OMP_NUM_THREADS=1 \
    --environment MKL_NUM_THREADS=1 \
    --large-shm \
    --command -- bash -c "
        set -e
        set -o pipefail
        umask 077
        cd $PROJECT_DIR
        mkdir -p $OUTPUT_DIR
        python -u -m scripts.inference_szcore_dataset \
            --dataset-dir $DATASET_DIR \
            --weights $WEIGHTS \
            --output-dir $OUTPUT_DIR \
            --stride 1 \
            --batch-size 64 \
            --device cuda:0 \
            2>&1 | tee -a $OUTPUT_DIR/inference.log
    "
