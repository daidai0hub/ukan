# import torch
# import numpy as np
# from scipy.signal import savgol_filter
#
#
# def sg_noise_batch(rama_batch, window_length=11, polyorder=3, lr=0.1):
#     """
#     对输入的 (B, 1, 1024) 批量拉曼光谱进行 SG 去噪，并返回噪声成分 rama - denoised。
#
#     参数：
#     - rama_batch: torch.Tensor, shape = (B, 1, 1024)
#     - window_length: SG滤波窗口长度（必须为奇数）
#     - polyorder: 多项式拟合阶数
#     - lr: 控制去噪强度，lr=1为全平滑，lr=0为保留原始信号
#
#     返回：
#     - noise: torch.Tensor, shape = (B, 1, 1024)，表示每个样本的噪声成分
#     """
#     if not isinstance(rama_batch, torch.Tensor):
#         raise TypeError("输入必须是torch.Tensor")
#
#     if rama_batch.dim() != 3 or rama_batch.size(1) != 1:
#         raise ValueError("输入形状必须为 (B, 1, 1024)")
#
#     rama_np = rama_batch.squeeze(1).cpu().numpy()  # (B, 1024)
#
#     # SG滤波
#     smoothed_np = np.array([
#         savgol_filter(r, window_length=window_length, polyorder=polyorder)
#         for r in rama_np
#     ])
#
#     # 插值混合
#     denoised_np = rama_np * (1 - lr) + smoothed_np * lr
#
#     # 噪声为原始 - 去噪
#     noise = rama_np - denoised_np
#
#     return torch.tensor(noise, dtype=rama_batch.dtype, device=rama_batch.device).unsqueeze(1)  # (B, 1, 1024)
import torch
import numpy as np
from scipy.signal import savgol_filter


def sg_noise_batch(rama_batch, window_length=15, polyorder=3, lr=1.0):
    """
    对输入的 (B, 1, 1024) 批量拉曼光谱进行 SG 去噪。

    优化后的参数说明：
    - window_length=15: 增大窗口以获得更强的平滑效果 (必须是奇数)。
                        如果峰很尖锐，改回 9 或 11；如果噪声很大，试着 21 或 25。
    - polyorder=3:      3阶多项式拟合，在去噪和保留峰形之间取得平衡。
    - lr=1.0:           完全使用平滑后的信号。
                        原代码中 lr=0.1 意味着保留了 90% 的噪声，导致去噪无效。

    参数：
    - rama_batch: torch.Tensor, shape = (B, 1, 1024)
    - window_length: int, 滤波窗口长度
    - polyorder: int, 多项式阶数
    - lr: float, 混合比例 (0.0 - 1.0)。1.0 代表完全使用去噪后的信号。

    返回：
    - noise: torch.Tensor, shape = (B, 1, 1024)，表示被移除的噪声成分
    """
    if not isinstance(rama_batch, torch.Tensor):
        raise TypeError("输入必须是torch.Tensor")

    if rama_batch.dim() != 3 or rama_batch.size(1) != 1:
        raise ValueError("输入形状必须为 (B, 1, 1024)")

    # 确保在 CPU 上进行 scipy 计算
    rama_np = rama_batch.squeeze(1).detach().cpu().numpy()  # (B, 1024)

    # SG滤波
    # axis=-1 确保对最后一个维度 (1024) 进行滤波
    smoothed_np = savgol_filter(rama_np, window_length=window_length, polyorder=polyorder, axis=-1)

    # 插值混合 (通常设为 1.0)
    # 结果 = 原始 * (1 - lr) + 平滑 * lr
    denoised_np = rama_np * (1 - lr) + smoothed_np * lr

    # 计算噪声成分: 原始 - 去噪后
    noise_np = rama_np - denoised_np

    # 转回 Tensor 并保持原有设备
    return torch.tensor(noise_np, dtype=rama_batch.dtype, device=rama_batch.device).unsqueeze(1)