#!/bin/bash

# source /workspace/miniconda3/bin/activate
# conda activate nemo

# cd "$(dirname "$0")/.."
# export PYTHONPATH=$PWD:$PYTHONPATH

# export NCCL_DEBUG=INFO
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export TORCH_DISTRIBUTED_DEBUG=DETAIL
# export OMP_NUM_THREADS=1

MASTER_ADDR=$(hostname -I | awk '{print $1}')
MASTER_PORT=${MASTER_PORT:-29900}
NODE_RANK=${1:-0}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
CONFIG_FILE="examples/vlm_finetune/qwen3/qwen3_vl_b4_uniform_4b_instruct_mmfineresone.yaml"
# LOG_FILE="logs/b4_uniform_4b_instruct_${NODE_RANK}_${TIMESTAMP}.log"
LOG_FILE="logs/b4_uniform_4b_instruct_${NODE_RANK}.log"
mkdir -p "$(dirname "$LOG_FILE")"

nohup torchrun --nproc-per-node=8 \
  --nnodes=1 \
  --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  examples/vlm_finetune/finetune.py \
  --config $CONFIG_FILE > $LOG_FILE 2>&1 &
