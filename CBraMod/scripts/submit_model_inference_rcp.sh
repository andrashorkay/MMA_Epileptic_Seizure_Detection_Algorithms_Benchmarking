#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 RUN DATASET WEIGHTS_FILENAME"
    echo "RUN: run01, run02, run03 or run04"
    echo "DATASET: validation, test, siena, seizeit, tuh"
    exit 1
fi

RUN="$1"
DATASET="$2"
WEIGHTS_FILENAME="$3"

PROJECT_DIR="/mnt/home/seizure-benchmark/CBraMod"
EXPERIMENT_ROOT="/mnt/home/seizure-benchmark/experiments"
DATASET_ROOT="/mnt/course-cs-433/shared-ro/szcore/bids"

case "$RUN" in
    run01)
        EXPERIMENT_DIR="$EXPERIMENT_ROOT/cbramod_chbmit_run01"
        ;;
    run02)
        EXPERIMENT_DIR="$EXPERIMENT_ROOT/cbramod_chbmit_run02_oversampling"
        ;;
    run03)
        EXPERIMENT_DIR="$EXPERIMENT_ROOT/cbramod_chbmit_run03_augmented"
        ;;
    run04)
        EXPERIMENT_DIR="$EXPERIMENT_ROOT/cbramod_chbmit_run04_reproduction"
        ;;
    *)
        echo "Unknown run: $RUN"
        exit 1
        ;;
esac

if [[ ! "$WEIGHTS_FILENAME" =~ ^[a-zA-Z0-9_.-]+\.pth$ ]]; then
    echo "Invalid model filename"
    exit 1
fi

WEIGHTS="$EXPERIMENT_DIR/$WEIGHTS_FILENAME"

SUBJECT_ARGS=""

case "$DATASET" in
    validation)
        DATASET_DIR="$DATASET_ROOT/chbmit"
        OUTPUT_DIR="$EXPERIMENT_DIR/validation_predictions"

        if [[ "$RUN" == "run04" ]]; then
            SUBJECT_ARGS="--subjects 22"
        else
            SUBJECT_ARGS="--subjects 20 22"
        fi
        ;;
    test)
        DATASET_DIR="$DATASET_ROOT/chbmit"
        OUTPUT_DIR="$EXPERIMENT_DIR/test_predictions"
        SUBJECT_ARGS="--subjects 23 24"
        ;;
    siena|seizeit|tuh)
        DATASET_DIR="$DATASET_ROOT/$DATASET"
        OUTPUT_DIR="$EXPERIMENT_DIR/cross_dataset/${DATASET}_predictions"
        ;;
    *)
        echo "Unknown dataset: $DATASET"
        exit 1
        ;;
esac

JOB_NAME="${JOB_NAME_OVERRIDE:-cbramod-${RUN}-${DATASET}}"

echo "Job: $JOB_NAME"
echo "Dataset: $DATASET_DIR"
echo "Weights: $WEIGHTS"
echo "Output: $OUTPUT_DIR"

runai submit "$JOB_NAME" \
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
        test -f $WEIGHTS
        test -d $DATASET_DIR
        mkdir -p $OUTPUT_DIR
        echo Starting inference

        python -u -m scripts.inference_szcore_dataset \
            --dataset-dir $DATASET_DIR \
            --weights $WEIGHTS \
            --output-dir $OUTPUT_DIR \
            --stride 1 \
            --batch-size 64 \
            --device cuda:0 \
            $SUBJECT_ARGS \
            2>&1 | tee -a $OUTPUT_DIR/inference.log
    "
