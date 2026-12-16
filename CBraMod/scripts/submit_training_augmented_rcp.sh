#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/mnt/home/seizure-benchmark/CBraMod"
DATASET_DIR="/mnt/course-cs-433/scratch-g02/cbramod/chbmit_split"
AUGMENTATION_DIR="/mnt/course-cs-433/scratch-g02/cbramod/chbmit_augmentation/train"
EXPERIMENT_DIR="/mnt/home/seizure-benchmark/experiments/cbramod_chbmit_run03_augmented"

runai submit cbramod-augmented-v2 \
    --project "${RCP_PROJECT:?Set RCP_PROJECT}" \
    --interactive \
    --gpu 1 \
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

        python -u -m finetuning.finetune_main_augmented_rcp \
            --downstream_dataset CHB-MIT \
            --datasets_dir $DATASET_DIR \
            --augmentation_dir $AUGMENTATION_DIR \
            --model_dir $EXPERIMENT_DIR \
            --cuda 0 \
            --epochs 50 \
            --batch_size 64 \
            --lr 0.0001 \
            --weight_decay 0.05 \
            --optimizer AdamW \
            --clip_value 1 \
            --dropout 0.1 \
            --classifier all_patch_reps \
            --num_of_classes 2 \
            --num_workers 4 \
            --seed 3407 \
            2>&1 | tee -a $EXPERIMENT_DIR/training.log
    "
