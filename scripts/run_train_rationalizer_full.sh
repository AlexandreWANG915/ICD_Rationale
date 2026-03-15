#!/bin/bash
# Train HDT Self-Rationalizer for ICD coding (full code list, 3681 codes)
#
# Usage:
#   bash scripts/run_train_rationalizer_full.sh          # 8 GPU
#   NGPU=1 bash scripts/run_train_rationalizer_full.sh   # single GPU
#
# To resume from teacher checkpoint (skip warmup):
#   RESUME=outputs/rationalizer_full/teacher_checkpoint.pt bash scripts/run_train_rationalizer_full.sh

cd /data/hdt

# === Config ===
NGPU=${NGPU:-8}
DATA_PATH="data/mimiciii_icd9_full_with_sections.feather"
CHECKPOINT="howey/HDT-E"
OUTPUT_DIR="outputs/rationalizer_full"

EPOCHS=100
BATCH_SIZE=8          # per GPU
LR=5e-5              # PLM-ICD default
WEIGHT_DECAY=0.0      # PLM-ICD default
GRAD_CLIP=1.0
GRAD_CLIP_TYPE="norm"   # "norm" (PLM-ICD style), "value" (RTP style), "none"
WARMUP_EPOCHS=50      # longer warmup for full code list
MAX_LENGTH=8192
NUM_WORKERS=8

# Loss weights (clf higher for full due to BCE being small with 3681 labels)
CLF_WEIGHT=10.0
POS_WEIGHT=0.2
COMP_WEIGHT=1.0
REG_WEIGHT=1.0

# Resume from teacher checkpoint (optional)
RESUME=${RESUME:-""}

WANDB_PROJECT="hdt-self-rationalizer"
WANDB_RUN_NAME="full_clf${CLF_WEIGHT}_pos${POS_WEIGHT}_warm${WARMUP_EPOCHS}_lr${LR}"

# === Launch ===
CMD="scripts/train_rationalizer.py \
    --data_path $DATA_PATH \
    --checkpoint $CHECKPOINT \
    --output_dir $OUTPUT_DIR \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --weight_decay $WEIGHT_DECAY \
    --grad_clip $GRAD_CLIP \
    --grad_clip_type $GRAD_CLIP_TYPE \
    --warmup_epochs $WARMUP_EPOCHS \
    --max_length $MAX_LENGTH \
    --num_workers $NUM_WORKERS \
    --clf_weight $CLF_WEIGHT \
    --pos_weight $POS_WEIGHT \
    --comp_weight $COMP_WEIGHT \
    --reg_weight $REG_WEIGHT \
    --wandb_project $WANDB_PROJECT \
    --wandb_run_name $WANDB_RUN_NAME"

# Add resume if specified
if [ -n "$RESUME" ]; then
    CMD="$CMD --resume_teacher $RESUME"
fi

if [ "$NGPU" -gt 1 ]; then
    echo "Launching DDP training with $NGPU GPUs..."
    torchrun --nproc_per_node=$NGPU $CMD
else
    echo "Launching single GPU training..."
    python $CMD
fi
