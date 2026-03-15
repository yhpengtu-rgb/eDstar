import os
import sys, os, random
current_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../")
sys.path.append(current_dir)

import json
import torch
import re
import numpy as np
from tqdm import tqdm
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from glob import glob

# --- 1. 初始化模型与处理器 ---
model_id = "./pretrained_models/Qwen/Qwen3-VL-2B-Instruct" 
device = "cuda" if torch.cuda.is_available() else "cpu"

model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2", 
    device_map="auto"
).eval()
processor = AutoProcessor.from_pretrained(model_id)

# --- 2. 实例化 Dataset ---
from nemo_automodel.components.datasets.vlm.datasets import qwen_vl_dataset 
dataset_args = {
    "path_or_dataset": "datasets/mixed-8192-b4-tiny",
    "root_dir": "datasets",
    "max_len": 8192,
    "test_in_mmfine": True
}
ds = qwen_vl_dataset(**dataset_args)

output_dir = "./logits_results"
os.makedirs(output_dir, exist_ok=True)

# --- 3. 配置参数 ---
BATCH_SIZE = 3
TOP_K = 256  # [新增] 蒸馏保留的 Top-K 数量

num_samples = len(ds)
indices = list(range(num_samples))
random.shuffle(indices)

def run_inference():
    batch_queue = [] 
    
    with torch.no_grad():
        for i in tqdm(indices, desc="Processing samples"):
            # 同时检查 .npy (旧) 或 .npz (新) 是否存在
            if len(glob(os.path.join(output_dir, f"sample_{i}.np*"))): continue
            
            messages = ds[i]
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages, return_video_kwargs=True, return_video_metadata=True,
                image_patch_size=processor.image_processor.patch_size
            )
            v_meta = [_[1] for _ in video_inputs] if video_inputs else None
            v_in = [_[0] for _ in video_inputs] if video_inputs else None
            
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            text = re.sub(r"(<\|im_start\|>assistant)\n+", r"\1\n", text)
            
            batch_queue.append((i, text, image_inputs, v_in, video_kwargs, v_meta))

            if len(batch_queue) == BATCH_SIZE or (i == indices[-1] and len(batch_queue) > 0):
                b_indices = [x[0] for x in batch_queue]
                b_texts = [x[1] for x in batch_queue]
                b_images = []
                for x in batch_queue: b_images.extend(x[2] if x[2] else [])
                b_videos = []
                for x in batch_queue: b_videos.extend(x[3] if x[3] else [])
                
                inputs = processor(
                    text=b_texts, images=b_images if b_images else None,
                    videos=b_videos if b_videos else None,
                    padding=True, return_tensors="pt"
                ).to(model.device)

                outputs = model(**inputs)
                
                # --- 修改后的保存逻辑 ---
                for j, sample_idx in enumerate(b_indices):
                    valid_len = inputs.attention_mask[j].sum().item()
                    # 1. 获取该样本的有效 Logits
                    sample_logits = outputs.logits[j, :valid_len] # (Seq_Len, Vocab_Size)
                    
                    # 2. 计算 Top-K (在 GPU 上计算，速度极快)
                    vals, idxs = torch.topk(sample_logits.to(torch.float32), k=TOP_K, dim=-1)
                    
                    # 3. 转换为 Numpy 并指定类型保存
                    # values 存为 fp16，indices 存为 int32
                    save_path = os.path.join(output_dir, f"sample_{sample_idx}.npz")
                    np.savez_compressed(
                        save_path, 
                        values=vals.cpu().numpy().astype(np.float16),
                        indices=idxs.cpu().numpy().astype(np.int32)
                    )
                
                batch_queue = [] 
                if i % 10 == 0: torch.cuda.empty_cache()

if __name__ == "__main__":
    run_inference()