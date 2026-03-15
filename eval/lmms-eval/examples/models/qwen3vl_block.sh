#!/bin/bash
export HF_HOME="datasets"

source /inspire/hdd/project/chineseculture/public/chenbaoyou/miniconda3/bin/activate
conda activate nemo

export PYTHONPATH=/inspire/hdd/project/chineseculture/public/chenbaoyou/workspace/Automodel
export HF_TOKEN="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"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_READ_TIMEOUT=300

tasks="mmmu_val,mmmu_pro_standard,mme,realworldqa,mmstar,mmstar_oc,ai2d,chartqa,ocrbench,ocrbench_v2,hrbench4k,vsibench"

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