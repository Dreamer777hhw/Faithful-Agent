#!/bin/bash
set -x

CUDA_VISIBLE_DEVICES=/CUDA_VISIBLE_DEVICES
CONFIG_PATH=/CONFIG_PATH
LOG_DIR=/LOG_DIR
LLAMA_FACTORY_DIR=/LLAMA_FACTORY_DIR

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}

mkdir -p ${LOG_DIR}
LOG_FILE="${LOG_DIR}/sft_$(date +%Y%m%d_%H%M%S).log"

cd ${LLAMA_FACTORY_DIR}

DISABLE_VERSION_CHECK=1 FORCE_TORCHRUN=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} setsid llamafactory-cli train ${CONFIG_PATH} > ${LOG_FILE} 2>&1 &

echo "Training started in background!"
echo "Log file: ${LOG_FILE}"
echo "To monitor: tail -f ${LOG_FILE}"

