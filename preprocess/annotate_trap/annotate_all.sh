#!/bin/bash
set -x

MODEL_PATH=/MODEL_PATH
BATCH_SIZE=/BATCH_SIZE
DEVICE_IDS=/DEVICE_IDS
TENSOR_PARALLEL_SIZE=/TENSOR_PARALLEL_SIZE
SEED=/SEED
ANNOTATE_SCRIPT=/ANNOTATE_SCRIPT

FILES=(
    /INPUT_FILE_1
    /INPUT_FILE_2
)

for INPUT_FILE in "${FILES[@]}"; do
    echo "=========================================="
    echo "Processing file: $INPUT_FILE"
    echo "=========================================="
    
    python ${ANNOTATE_SCRIPT} \
        --input_file "$INPUT_FILE" \
        --model_path "$MODEL_PATH" \
        --batch_size $BATCH_SIZE \
        --device_ids "$DEVICE_IDS" \
        --tensor_parallel_size $TENSOR_PARALLEL_SIZE \
        --seed $SEED \
        --trap_mode
    
    echo ""
done

echo "All files processed!"

