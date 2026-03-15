import torch
from flash_attn import flash_attn_func

# 设置设备
device = "cuda"
dtype = torch.float16 # Flash-Attn 必须使用 float16 或 bfloat16

# 构造模拟输入 (Batch, SeqLen, Heads, Dim)
# A100 支持 Head Dim 为 8 的倍数，最高到 256
q = torch.randn(2, 128, 8, 64, device=device, dtype=dtype, requires_grad=True)
k = torch.randn(2, 128, 8, 64, device=device, dtype=dtype, requires_grad=True)
v = torch.randn(2, 128, 8, 64, device=device, dtype=dtype, requires_grad=True)

try:
    # 执行 Flash Attention 函数
    output = flash_attn_func(q, k, v, causal=True)
    
    # 验证输出形状
    print("验证成功：Flash Attention 函数运行正常！")
    print(f"输出形状: {output.shape}")
    
    # 执行反向传播验证（进一步确认为 CUDA 13.1 编译的内核是否兼容）
    output.backward(torch.randn_like(output))
    print("反向传播验证成功！")

except Exception as e:
    print("\n--- 验证失败 ---")
    print(f"错误类型: {type(e).__name__}")
    print(f"错误信息: {e}")