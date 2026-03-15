#!/bin/bash
export HF_HOME="datasets"

source /inspire/hdd/project/chineseculture/public/chenbaoyou/miniconda3/bin/activate
conda activate nemo

export PYTHONPATH=/inspire/hdd/project/chineseculture/public/chenbaoyou/workspace/Automodel
export HF_TOKEN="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"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_READ_TIMEOUT=300

# use Qwen3-8B as llm judge.
CUDA_VISIBLE_DEVICES=0,1,2,3 \
nohup python3 -m vllm.entrypoints.openai.api_server \
    --model pretrained_models/Qwen/Qwen3-8B \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.6 \
    --max-model-len 20480 \
    --port 8000 \
    --served-model-name qwen3-8b > vllm_server_mathverse.log 2>&1 &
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

for task in ${tasks//,/ }; do
    MODEL="pretrained_models/Qwen/Qwen3-VL-4B-Instruct"
    MODEL_NAME=$(basename $(dirname "$MODEL"))
    STEP_NAME=$(basename "$MODEL")
    OUTPUT_DIR="eval_results/$task"
    mkdir -p "$OUTPUT_DIR"

    LOG_FILE="$OUTPUT_DIR/${MODEL_NAME}_${STEP_NAME}.log"

    accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
        --model qwen3_vl \
        --model_args="pretrained=$MODEL,max_pixels=4194304,attn_implementation=flash_attention_2,interleave_visuals=False" \
        --tasks "$task" \
        --batch_size 1 \
        --output_path "$OUTPUT_DIR" \
        --verbosity=DEBUG 2>&1 | tee "$LOG_FILE"
done