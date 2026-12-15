#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/mnt/home/seizure-benchmark/CBraMod"
EXPERIMENT_DIR="/mnt/home/seizure-benchmark/experiments/cbramod_chbmit_run04_reproduction"
DATA_DIR="/mnt/course-cs-433/scratch-g02/cbramod/run04_reproduction"
RAW_DIR="/mnt/course-cs-433/shared-ro/szcore/raw/physionet.org/files/chbmit/1.0.0"

runai submit cbramod-run04-preprocessing \
    --project "${RCP_PROJECT:?Set RCP_PROJECT}" \
    --interactive \
    --gpu 0 \
    --cpu 4 \
    --cpu-limit 8 \
    --memory 16G \
    --memory-limit 32G \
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
    --large-shm \
    --command -- bash -c "
        set -e
        set -o pipefail
        umask 077
        cd $PROJECT_DIR
        mkdir -p $EXPERIMENT_DIR
        mkdir -p $DATA_DIR
        test -d $RAW_DIR

        python -m pip show pyedflib

        echo Starting original CBraMod preprocessing stage 1

        python -u preprocessing/CHB-MIT/process1.py \
            2>&1 | tee $EXPERIMENT_DIR/preprocessing_stage1.log

        echo Stage 1 completed

        echo Starting original CBraMod preprocessing stage 2

        python -u preprocessing/CHB-MIT/process2.py \
            2>&1 | tee $EXPERIMENT_DIR/preprocessing_stage2.log

        echo Stage 2 completed

        echo Run 04 preprocessing completed successfully
    "