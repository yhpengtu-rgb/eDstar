#!/bin/bash

source /workspace/miniconda3/bin/activate
conda activate nemo

cd /workspace/Automodel
root_path="$(pwd)"
export PYTHONPATH=$root_path:$PYTHONPATH

# export NCCL_DEBUG=INFO
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export TORCH_DISTRIBUTED_DEBUG=DETAIL
# export OMP_NUM_THREADS=1

nohup torchrun --nproc-per-node=8 \
  --master_port 29300 \
  examples/vlm_finetune/finetune.py \
  --config examples/vlm_finetune/qwen3/qwen3_vl_b4_uniform_t_2b_instruct.yaml > qwen3_vl_b4_uniform_t_2b_instruct.log 2>&1 &
