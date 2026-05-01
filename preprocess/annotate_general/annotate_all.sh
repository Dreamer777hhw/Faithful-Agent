#!/bin/bash

MODEL_PATH="/MODEL_PATH"
BATCH_SIZE=512
DEVICE_IDS="[0,1,2,3,4,5,6,7]"
TENSOR_PARALLEL_SIZE=8
SEED=42

FILES=(
    "/INPUT_FILE_1"
    "/INPUT_FILE_2"
)

for INPUT_FILE in "${FILES[@]}"; do
    echo "=========================================="
    echo "Processing file: $INPUT_FILE"
    echo "=========================================="
    
    python /ANNOTATE_SCRIPT_PATH \
        --input_file "$INPUT_FILE" \
        --model_path "$MODEL_PATH" \
        --batch_size $BATCH_SIZE \
        --device_ids "$DEVICE_IDS" \
        --tensor_parallel_size $TENSOR_PARALLEL_SIZE \
        --seed $SEED
    
    echo ""
done

echo "All files processed!"
