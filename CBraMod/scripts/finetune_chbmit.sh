#!/usr/bin/env bash
set -euo pipefail

# Run from the CBraMod repository root
cd "$(dirname "$0")/.."

# Input and output directories
DATA_DIR="data/chbmit_split"
WEIGHTS="pretrained_weights/pretrained_weights.pth"
MODEL_DIR="outputs/chbmit_finetuned"

# Verify the pretrained weights exist
if [ ! -f "$WEIGHTS" ]; then
    echo "ERROR: Pretrained weights not found: $WEIGHTS"
    exit 1
fi

# Verify that preprocessing has been completed
for split in train val test; do
    if [ ! -d "$DATA_DIR/$split" ]; then
        echo "ERROR: Missing dataset directory: $DATA_DIR/$split"
        exit 1
    fi
done

mkdir -p "$MODEL_DIR"

# Fine-tune CBraMod for seizure detection
python finetune_main_rcp.py \
    --downstream_dataset CHB-MIT \
    --datasets_dir "$DATA_DIR" \
    --foundation_dir "$WEIGHTS" \
    --model_dir "$MODEL_DIR" \
    --cuda 0 \
    --epochs 50 \
    --batch_size 64 \
    --lr 0.0001 \
    --weight_decay 0.05 \
    --optimizer AdamW \
    --classifier all_patch_reps