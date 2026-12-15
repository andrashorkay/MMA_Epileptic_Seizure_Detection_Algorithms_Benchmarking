#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/mnt/home/seizure-benchmark/CBraMod"
DATASET_DIR="/mnt/course-cs-433/shared-ro/szcore/bids/chbmit"
OUTPUT_DIR="/mnt/course-cs-433/scratch-g02/cbramod/chbmit_augmentation/train"
LOG_DIR="/mnt/home/seizure-benchmark/experiments/cbramod_chbmit_run03_augmented"

runai submit cbramod-augmentation \
    --project "${RCP_PROJECT:?Set RCP_PROJECT}" \
    --interactive \
    --gpu 0 \
    --cpu 0.25 \
    --cpu-limit 2 \
    --memory 1G \
    --memory-limit 2G \
    --image pytorch/pytorch:2.4.1-cuda12.4-cudnn9-devel \
    --run-as-uid "${RCP_UID:?Set RCP_UID}" \
    --run-as-gid "${RCP_GID:?Set RCP_GID}" \
    --supplemental-groups "${RCP_SUPPLEMENTAL_GROUPS:?Set RCP_SUPPLEMENTAL_GROUPS}" \
    --existing-pvc claimname=home,path=/mnt/home \
    --existing-pvc claimname=course-cs-433-scratch-g02,path=/mnt/course-cs-433/scratch-g02 \
    --existing-pvc claimname=course-cs-433-shared-ro,path=/mnt/course-cs-433/shared-ro \
    --environment HOME=/mnt/home \
    --environment OMP_NUM_THREADS=1 \
    --environment MKL_NUM_THREADS=1 \
    --command -- bash -c "
        set -e
        set -o pipefail
        umask 077

        cd $PROJECT_DIR

        mkdir -p $OUTPUT_DIR
        mkdir -p $LOG_DIR

        python -u -m scripts.preprocess_szcore_augmentation \
            --dataset-dir $DATASET_DIR \
            --output-dir $OUTPUT_DIR \
            2>&1 | tee -a $LOG_DIR/augmentation.log
    "
