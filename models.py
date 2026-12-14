# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from typing import Optional
#
#
# # ───────────────────────────────
# # 基础模块 (用于标准 CNN 部分)
# # ───────────────────────────────
# class ConvBlock1D(nn.Sequential):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
#                  padding=1, activation=None):
#         if activation is None:
#             activation = nn.ReLU(inplace=True)
#         super().__init__(
#             nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
#             nn.BatchNorm1d(out_channels),
#             activation,
#         )
#
#
# class UpBlock1D(nn.Sequential):
#     def __init__(self, in_channels, out_channels, mode='nearest'):
#         super().__init__(
#             nn.Upsample(scale_factor=2, mode=mode),
#             ConvBlock1D(in_channels, out_channels)
#         )
#
#
# # ───────────────────────────────
# # UNet 基类
# # ───────────────────────────────
# class BaseUNet1D(nn.Module):
#     def __init__(self,
#                  ConvBlock,
#                  UpBlock,
#                  final_activation: Optional[nn.Module] = None):
#         super().__init__()
#         self.final_activation = final_activation
#
#         # Encoder
#         self.down1 = ConvBlock(1, 64)
#         self.pool1 = nn.MaxPool1d(2)
#         self.down2 = ConvBlock(64, 128)
#         self.pool2 = nn.MaxPool1d(2)
#         self.down3 = ConvBlock(128, 256)
#         self.pool3 = nn.MaxPool1d(2)
#
#         self.bottleneck = ConvBlock(256, 512)
#
#         # Decoder
#         self.up3 = UpBlock(512, 256)
#         self.conv3 = ConvBlock(512, 256)
#
#         self.up2 = UpBlock(256, 128)
#         self.conv2 = ConvBlock(256, 128)
#
#         self.up1 = UpBlock(128, 64)
#         self.conv1 = ConvBlock(128, 64)
#
#         self.out_conv = nn.Conv1d(64, 1, kernel_size=1)
#
#     def forward(self, x):
#         # Encoder
#         d1 = self.down1(x)
#         p1 = self.pool1(d1)
#         d2 = self.down2(p1)
#         p2 = self.pool2(d2)
#         d3 = self.down3(p2)
#         p3 = self.pool3(d3)
#
#         # Bottleneck
#         bn = self.bottleneck(p3)
#
#         # Decoder
#         u3 = self.up3(bn)
#         if u3.size(2) != d3.size(2):
#             u3 = F.interpolate(u3, size=d3.size(2), mode='nearest')
#         u3 = torch.cat([u3, d3], dim=1)
#         u3 = self.conv3(u3)
#
#         u2 = self.up2(u3)
#         if u2.size(2) != d2.size(2):
#             u2 = F.interpolate(u2, size=d2.size(2), mode='nearest')
#         u2 = torch.cat([u2, d2], dim=1)
#         u2 = self.conv2(u2)
#
#         u1 = self.up1(u2)
#         if u1.size(2) != d1.size(2):
#             u1 = F.interpolate(u1, size=d1.size(2), mode='nearest')
#         u1 = torch.cat([u1, d1], dim=1)
#         u1 = self.conv1(u1)
#
#         out = self.out_conv(u1)
#         if self.final_activation is not None:
#             out = self.final_activation(out)
#         return out
#
#
# # ───────────────────────────────
# # 纯 UNet 实现
# # ───────────────────────────────
# class UNet1D(BaseUNet1D):
#     def __init__(self, final_activation: Optional[nn.Module] = None):
#         super().__init__(ConvBlock1D, UpBlock1D, final_activation)
#
#
# # ───────────────────────────────
# # KAN 核心模块 (KANConv1D) - 纯 KAN 版
# # ───────────────────────────────
# class KANConv1D(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, polynomial_order=3):
#         """
#         纯 KAN 卷积层：去除 Base 分支，只保留多项式分支。
#         """
#         super().__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.polynomial_order = polynomial_order
#
#         # 1. Polynomial Transformation (KAN 核心)
#         # 移除了 self.base_conv (双通道设计中的线性通道)
#         # 只保留通过多项式展开后的卷积
#         self.poly_conv = nn.Conv1d(
#             in_channels * (polynomial_order + 1),
#             out_channels,
#             kernel_size,
#             stride,
#             padding,
#             bias=False
#         )
#
#         self.norm = nn.BatchNorm1d(out_channels)
#
#         # 初始化
#         nn.init.normal_(self.poly_conv.weight, mean=0.0, std=0.02)
#
#     def forward(self, x):
#         # 1. 归一化输入到 [-1, 1] 区间 (Chebyshev 多项式定义域要求)
#         x_norm = torch.tanh(x)
#
#         # 2. 生成切比雪夫多项式特征
#         cheby_list = [x_norm]  # T1 (近似)
#         t_prev_2 = torch.ones_like(x_norm)  # T0
#         t_prev_1 = x_norm
#
#         for _ in range(1, self.polynomial_order + 1):
#             t_curr = 2 * x_norm * t_prev_1 - t_prev_2
#             cheby_list.append(t_curr)
#             t_prev_2, t_prev_1 = t_prev_1, t_curr
#
#         # 3. 拼接所有阶数特征
#         poly_input = torch.cat(cheby_list, dim=1)
#
#         # 4. 卷积 (加权求和)
#         poly_output = self.poly_conv(poly_input)
#
#         # 5. 输出 (没有 base_output 相加，只有纯 KAN 输出)
#         output = self.norm(poly_output)
#
#         return output
#
#
# # ───────────────────────────────
# # KAN Block (无分支，纯 KAN)
# # ───────────────────────────────
# class KANConvBlock1D(nn.Sequential):
#     def __init__(self, in_channels, out_channels):
#         super().__init__(
#             # 第一层：纯 KAN 卷积 (无 Base 通道, 无 ReLU)
#             KANConv1D(in_channels, out_channels, padding=1, polynomial_order=3),
#
#             # 第二层：纯 KAN 卷积 (无 Base 通道, 无 ReLU)
#             KANConv1D(out_channels, out_channels, padding=1, polynomial_order=3)
#         )
#
#
# class KANUpBlock1D(nn.Sequential):
#     def __init__(self, in_channels, out_channels, mode='nearest'):
#         super().__init__(
#             nn.Upsample(scale_factor=2, mode=mode),
#             KANConvBlock1D(in_channels, out_channels)
#         )
#
#
# # ───────────────────────────────
# # UNet + KAN 实现
# # ───────────────────────────────
# class UNet_KAN_1D(BaseUNet1D):
#     def __init__(self, final_activation: Optional[nn.Module] = None):
#         super().__init__(KANConvBlock1D, KANUpBlock1D, final_activation)
#
#
# # ───────────────────────────────
# # (兼容旧版引用) CNN1D
# # ───────────────────────────────
# class CNN1D(BaseUNet1D):
#     def __init__(self, final_activation: Optional[nn.Module] = None):
#         super().__init__(ConvBlock1D, UpBlock1D, final_activation)
#
#
# # ───────────────────────────────
# # 测试
# # ───────────────────────────────
# if __name__ == '__main__':
#     print("Testing CNN1D (Standard ReLU)...")
#     model = CNN1D()
#     x = torch.rand(1, 1, 1024)
#     y = model(x)
#     print(f"CNN1D Output: {y.shape}")
#
#     print("\nTesting UNet_KAN_1D (Pure KAN, No Base Branch)...")
#     model_kan = UNet_KAN_1D()
#     y_kan = model_kan(x)
#     print(f"KAN Output: {y_kan.shape}")









import torch
import torch.nn as nn
from typing import Optional  # ← 新增

# ───────────────────────────────
# 基础模块
# ───────────────────────────────
class ConvBlock1D(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, activation=nn.ReLU(inplace=True)):
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm1d(out_channels),
            activation,
        )

class UpBlock1D(nn.Sequential):
    def __init__(self, in_channels, out_channels, mode='nearest'):
        super().__init__(
            nn.Upsample(scale_factor=2, mode=mode),
            ConvBlock1D(in_channels, out_channels)
        )

# ───────────────────────────────
# UNet 基类
# ───────────────────────────────
class BaseUNet1D(nn.Module):
    def __init__(self,
                 ConvBlock,
                 UpBlock,
                 final_activation: Optional[nn.Module] = None):  # ← 修改
        super().__init__()
        self.final_activation = final_activation

        self.down1 = ConvBlock(1,  64)
        self.pool1 = nn.MaxPool1d(2)
        self.down2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool1d(2)
        self.down3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool1d(2)

        self.bottleneck = ConvBlock(256, 512)

        self.up3 = UpBlock(512, 256)
        self.conv3 = ConvBlock(512, 256)
        self.up2 = UpBlock(256, 128)
        self.conv2 = ConvBlock(256, 128)
        self.up1 = UpBlock(128, 64)
        self.conv1 = ConvBlock(128, 64)

        self.out_conv = nn.Conv1d(64, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        p1 = self.pool1(d1)
        d2 = self.down2(p1)
        p2 = self.pool2(d2)
        d3 = self.down3(p2)
        p3 = self.pool3(d3)

        # Bottleneck
        bn = self.bottleneck(p3)

        # Decoder
        u3 = self.up3(bn)
        u3 = torch.cat([u3, d3], dim=1)
        u3 = self.conv3(u3)
        u2 = self.up2(u3)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.conv2(u2)
        u1 = self.up1(u2)
        u1 = torch.cat([u1, d1], dim=1)
        u1 = self.conv1(u1)

        out = self.out_conv(u1)
        if self.final_activation is not None:
            out = self.final_activation(out)
        return out

# ───────────────────────────────
# 纯 UNet
# ───────────────────────────────
class UNet1D(BaseUNet1D):
    def __init__(self,
                 final_activation: Optional[nn.Module] = None):  # ← 修改
        super().__init__(ConvBlock1D, UpBlock1D, final_activation)

# ───────────────────────────────
# UNet + KAN (Kernel Attention Network) 变体
## 标准 KAN 卷积层 (Chebyshev 实现)
# ───────────────────────────────
class KANConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, polynomial_order=3):
        """
        基于切比雪夫多项式的 KAN 卷积层
        Args:
            polynomial_order (int): 多项式的阶数 (对应 KAN 中的 grid size 概念)
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.polynomial_order = polynomial_order

        # 1. Base Transformation (类似于论文中的 b(x))
        # 负责处理输入的基础线性/SiLU部分，作为一个残差连接
        self.base_conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.base_activation = nn.SiLU()

        # 2. Polynomial Transformation (KAN 的核心)
        # 将输入扩展为 polynomial_order 个通道，然后通过卷积融合
        # 输入维度扩张: in_channels -> in_channels * (order + 1)
        self.poly_conv = nn.Conv1d(
            in_channels * (polynomial_order + 1),
            out_channels,
            kernel_size,
            stride,
            padding,
            bias=False
        )

        # 3. LayerNorm / BatchNorm (KAN 对归一化敏感)
        self.norm = nn.BatchNorm1d(out_channels)

        # 初始化权重 (KAN 需要较小的初始方差)
        nn.init.kaiming_uniform_(self.base_conv.weight, nonlinearity='linear')
        nn.init.normal_(self.poly_conv.weight, mean=0.0, std=0.02)

    def forward(self, x):
        # x shape: (B, C, L)

        # --- A. 基础分支 (Base) ---
        base_output = self.base_activation(self.base_conv(x))

        # --- B. KAN 多项式分支 (Polynomial) ---
        # 1. 归一化输入到 [-1, 1] 区间 (Chebyshev 多项式定义域要求)
        # 使用 Tanh 将数据软限制在 -1 到 1 之间，这是 KAN 的标准预处理
        x_norm = torch.tanh(x)

        # 2. 生成切比雪夫多项式特征
        # T_0(x) = 1
        # T_1(x) = x
        # T_n(x) = 2x * T_{n-1}(x) - T_{n-2}(x)
        cheby_list = []
        # order 0
        cheby_list.append(x_norm)  # 这里简化处理，直接用 x 作为 T1，常数项通常被 bias 吸收或忽略
        # order 1...N
        t_prev_2 = torch.ones_like(x_norm)  # T_0
        t_prev_1 = x_norm  # T_1

        for _ in range(1, self.polynomial_order + 1):
            # 递归公式: T_n = 2 * x * T_{n-1} - T_{n-2}
            t_curr = 2 * x_norm * t_prev_1 - t_prev_2
            cheby_list.append(t_curr)

            # 更新状态
            t_prev_2 = t_prev_1
            t_prev_1 = t_curr

        # 3. 拼接所有阶数特征
        # shape: (B, C * (order+1), L)
        poly_input = torch.cat(cheby_list, dim=1)

        # 4. 通过卷积进行加权求和
        poly_output = self.poly_conv(poly_input)

        # --- C. 融合 ---
        output = base_output + poly_output
        output = self.norm(output)

        return output


# ───────────────────────────────
# 适配 U-Net 的 Block
# ───────────────────────────────
class KANConvBlock1D(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            # 第一层 KAN 卷积
            KANConv1D(in_channels, out_channels, padding=1, polynomial_order=3),
            nn.ReLU(inplace=True),  # 虽然 KAN 自带非线性，但在深层网络中加一个 ReLU 往往更稳定

            # 第二层 KAN 卷积
            KANConv1D(out_channels, out_channels, padding=1, polynomial_order=3),
            nn.ReLU(inplace=True),
        )


# ───────────────────────────────
# (原来的其他类保持不变，这里仅展示 U-Net_KAN)
# ───────────────────────────────
class UNet_KAN_1D(BaseUNet1D):  # 假设 BaseUNet1D 依然引用你之前的代码
    def __init__(self, final_activation: Optional[nn.Module] = None):
        super().__init__(KANConvBlock1D, UpBlock1D, final_activation)

# ───────────────────────────────
# 工厂函数（若需要）
# ───────────────────────────────
def build_model(name: str, activation: str = 'tanh'):
    act = nn.Tanh() if activation == 'tanh' else None
    if name.lower() == 'unet':
        return UNet1D(final_activation=act)
    elif name.lower() in ('kan', 'unet_kan'):
        return UNet_KAN_1D(final_activation=act)
    else:
        raise ValueError(f'Unknown model name: {name}')



class baseCNN1D(nn.Module):
    def __init__(self,
                 ConvBlock,
                 UpBlock,
                 final_activation: Optional[nn.Module] = None):  # ← 修改
        super().__init__()
        self.final_activation = final_activation

        self.down1 = ConvBlock(1,  64)
        self.pool1 = nn.MaxPool1d(2)
        self.down2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool1d(2)
        self.down3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool1d(2)

        self.bottleneck = ConvBlock(256, 512)

        self.up3 = UpBlock(512, 256)
        self.conv3 = ConvBlock(256, 256)
        self.up2 = UpBlock(256, 128)
        self.conv2 = ConvBlock(128, 128)
        self.up1 = UpBlock(128, 64)
        self.conv1 = ConvBlock(64, 64)

        self.out_conv = nn.Conv1d(64, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        p1 = self.pool1(d1)
        d2 = self.down2(p1)
        p2 = self.pool2(d2)
        d3 = self.down3(p2)
        p3 = self.pool3(d3)

        # Bottleneck
        bn = self.bottleneck(p3)

        # Decoder
        u3 = self.up3(bn)
        u3 = self.conv3(u3)
        u2 = self.up2(u3)
        u2 = self.conv2(u2)
        u1 = self.up1(u2)
        u1 = self.conv1(u1)

        out = self.out_conv(u1)
        if self.final_activation is not None:
            out = self.final_activation(out)
        return out

# ───────────────────────────────
# 纯 UNet
# ───────────────────────────────
class CNN1D(BaseUNet1D):
    def __init__(self,
                 final_activation: Optional[nn.Module] = None):  # ← 修改
        super().__init__(ConvBlock1D, UpBlock1D, final_activation)

if __name__ in '__main__':
    model = CNN1D()
    x = torch.rand(1,1,1024)
    y = model(x)
    print(y.shape)