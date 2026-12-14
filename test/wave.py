import torch
import numpy as np
import pywt


def wave_noise_batch(rama_batch, wavelet='db4', level=5, lr=0.1, window_size=5):
    """
    对输入的 (B, 1, 1024) 批量拉曼光谱进行小波去噪，返回噪声成分（输入 - 去噪后）。

    参数：
    - rama_batch: torch.Tensor, shape = (B, 1, L)
    - wavelet: 小波类型，默认 'db4'
    - level: 小波分解级别
    - lr: 去噪强度缩放系数
    - window_size: 用于估计噪声的初始平滑窗口

    返回：
    - noise: torch.Tensor, shape = (B, 1, L)，每个光谱对应的噪声成分
    """
    if not isinstance(rama_batch, torch.Tensor):
        raise TypeError("输入必须是 torch.Tensor")

    if rama_batch.dim() != 3 or rama_batch.size(1) != 1:
        raise ValueError("输入形状必须为 (B, 1, L)")

    B, _, L = rama_batch.shape
    rama_np = rama_batch.squeeze(1).cpu().numpy()  # 转为 (B, L)

    noise_list = []

    for i in range(B):
        rama = rama_np[i]

        # 平滑估计
        if L <= window_size:
            smoothed = rama  # 不平滑
        else:
            smoothed = np.convolve(rama, np.ones(window_size) / window_size, mode='valid')

        # 自适应阈值
        noise_est = np.std(smoothed)
        threshold = noise_est * np.sqrt(2 * np.log(len(smoothed))) * lr

        # 小波分解
        coeffs = pywt.wavedec(smoothed, wavelet=wavelet, level=level)
        coeffs_thresh = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]

        # 小波重构
        denoised = pywt.waverec(coeffs_thresh, wavelet)

        # 对齐原始长度
        if len(denoised) < L:
            denoised = np.pad(denoised, (0, L - len(denoised)), mode='edge')
        elif len(denoised) > L:
            denoised = denoised[:L]

        # 保存噪声
        noise = rama - denoised
        noise_list.append(noise)

    # 返回 (B, 1, L)
    return torch.tensor(np.stack(noise_list), dtype=rama_batch.dtype, device=rama_batch.device).unsqueeze(1)
