#!/bin/bash
# Train HDT Self-Rationalizer for ICD coding (top-50)
#
# Usage:
#   bash scripts/run_train_rationalizer.sh          # 8 GPU
#   NGPU=1 bash scripts/run_train_rationalizer.sh   # single GPU

cd /data/hdt

# === Config ===
NGPU=${NGPU:-8}
DATA_PATH="data/mimiciii_icd9_50_with_sections.feather"
CHECKPOINT="howey/HDT-E"
OUTPUT_DIR="outputs/rationalizer_50"

EPOCHS=30
BATCH_SIZE=12         # per GPU, effective batch = BATCH_SIZE * NGPU
LR=1e-4
WEIGHT_DECAY=0.01
GRAD_CLIP=1.0
GRAD_CLIP_TYPE="norm"   # "norm" (PLM-ICD style), "value" (RTP style), "none"
WARMUP_EPOCHS=10
MAX_LENGTH=8192
NUM_WORKERS=8

# Loss weights
CLF_WEIGHT=2.0
POS_WEIGHT=1.0
COMP_WEIGHT=2.0
REG_WEIGHT=1.0

WANDB_PROJECT="hdt-self-rationalizer"
WANDB_RUN_NAME="icd50_clf${CLF_WEIGHT}_pos${POS_WEIGHT}_comp${COMP_WEIGHT}_reg${REG_WEIGHT}_warm${WARMUP_EPOCHS}"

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

if [ "$NGPU" -gt 1 ]; then
    echo "Launching DDP training with $NGPU GPUs..."
    torchrun --nproc_per_node=$NGPU $CMD
else
    echo "Launching single GPU training..."
    python $CMD
fi
