#!/bin/bash
export HF_HOME="datasets"

source /inspire/hdd/project/chineseculture/public/chenbaoyou/miniconda3/bin/activate
conda activate nemo
export PYTHONPATH=/inspire/hdd/project/chineseculture/public/chenbaoyou/workspace/Automodel

# use Qwen3-8B as llm judge.
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
nohup python3 -m vllm.entrypoints.openai.api_server \
    --model pretrained_models/Qwen/Qwen3-8B \
    --tensor-parallel-size 8 \
    --gpu-memory-utilization 0.7 \
    --max-model-len 20480 \
    --port 8000 \
    --served-model-name qwen3-8b > vllm_server.log 2>&1 &
VLLM_PID=$!
echo "Start vllm server, PID: $VLLM_PID"

# 等待 vLLM 服务完全启动
echo "Waiting for vLLM to be ready..."
until curl -s localhost:8000/v1/models > /dev/null; do
    sleep 20
    echo "Still waiting..."
done
echo "vLLM is up and running!"

tasks="mathverse_testmini"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
for task in ${tasks//,/ }; do
    MODEL="../../exps/qwen3_vl_b4_mask_4b_instruct/epoch_0_step_69999"
    MODEL_NAME=$(basename $(dirname "$MODEL"))
    STEP_NAME=$(basename "$MODEL")
    BLOCK_SIZE=4
    OUTPUT_DIR="eval_results/$task"
    mkdir -p "$OUTPUT_DIR"

    LOG_FILE="$OUTPUT_DIR/${MODEL_NAME}_${STEP_NAME}.log"

    accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
        --model qwen3_vl_block \
        --model_args="pretrained=$MODEL,max_pixels=4194304,block_size=$BLOCK_SIZE,attn_implementation=sdpa,interleave_visuals=False" \
        --tasks "$task" \
        --batch_size 1 \
        --output_path "$OUTPUT_DIR" \
        --verbosity=DEBUG 2>&1 | tee "$LOG_FILE"
done

kill $VLLM_PID
echo "Close vllm server ($VLLM_PID)"