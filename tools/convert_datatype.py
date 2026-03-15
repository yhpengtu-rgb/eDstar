import os
import torch
import numpy as np, random
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# --- 1. 配置参数 ---
INPUT_DIR = "./logits_results"
SAVE_DIR = INPUT_DIR #'/inspire/alluxio/project/sais-bio/public/eDstar_distillation_logits'
TOP_K = 256
MAX_WORKERS = 8  # 80G 显存建议开 12-16，平衡 IO 和显存

def convert_task(file_name):
    """单文件处理：读 -> GPU算 -> 写 -> 删"""
    if not file_name.endswith('.npy'):
        return False
    
    npy_path = os.path.join(INPUT_DIR, file_name)
    npz_path = os.path.join(SAVE_DIR, file_name.replace('.npy', '.npz'))
    
    # 断点续传
    if os.path.exists(npz_path):
        try: os.remove(npy_path)
        except: pass
        return True

    try:
        # 1. 内存映射读取 (减少 CPU 内存占用)
        data = np.load(npy_path, mmap_mode='r')
        
        # 2. 搬运到 GPU (在多进程中每个进程会有自己的 CUDA context)
        # 注意：对于多进程，我们显式指定 GPU 0（或你指定的卡）
        device = torch.device("cuda:0") 
        logits_gpu = torch.from_numpy(data).to(device, non_blocking=True).to(torch.float32)
        
        # 3. GPU Top-K 计算
        values, indices = torch.topk(logits_gpu, k=TOP_K, dim=-1)
        
        # 4. 传回 CPU
        v_cpu = values.cpu().numpy().astype(np.float16)
        i_cpu = indices.cpu().numpy().astype(np.int32)
        
        # 5. 存储 (使用 savez 提升 IO 速度)
        np.savez(npz_path, values=v_cpu, indices=i_cpu)
        
        # 6. 清理 GPU 缓存 (重要：防止多进程显存碎片)
        del logits_gpu, values, indices
        
        # 7. 成功后删除原文件
        if os.path.exists(npz_path) and os.path.getsize(npz_path) > 0:
            os.remove(npy_path)
            return True
        return False

    except Exception as e:
        # 如果读取报错（坏文件），直接清理
        if os.path.exists(npy_path):
            try: os.remove(npy_path)
            except: pass
        return False

def main():
    # 强制设置启动方法为 'spawn' 以安全使用 CUDA 多进程
    try:
        torch.multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"正在扫描: {INPUT_DIR}")
    all_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.npy')]
    
    if not all_files:
        print("未发现待转换文件。")
        return

    print(f"待处理: {len(all_files)} 个文件 | 显存容量: 80G")
    print(f"并发进程数: {MAX_WORKERS}")

    # 使用多进程而非多线程，因为 CPU 预处理和保存是瓶颈
    random.shuffle(all_files)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(tqdm(executor.map(convert_task, all_files), total=len(all_files), desc="GPU-Parallel Top-K"))

    success = sum(1 for r in results if r)
    print(f"\n处理完成！成功: {success}, 失败/损坏已清理: {len(all_files) - success}")

if __name__ == "__main__":
    main()