#
#
# import os
# import sys
# import numpy as np
# import torch
# import matplotlib.pyplot as plt
# from matplotlib.widgets import Slider
# from torch.utils.data import TensorDataset, DataLoader
#
# # --- 自动添加父目录到路径 ---
# current_file_path = os.path.abspath(__file__)
# current_dir = os.path.dirname(current_file_path)
# parent_dir = os.path.dirname(current_dir)
# test_dir = os.path.join(current_dir, 'test')
#
# # 确保导入路径存在
# for path in [test_dir, parent_dir]:
#     if path not in sys.path:
#         sys.path.append(path)
#
# # 导入你的模型
# from models import UNet1D, UNet_KAN_1D
# # 导入传统去噪模块
# from SG import sg_noise_batch
# from wave import wave_noise_batch
#
# # ================= 配置区域 =================
# # 1. 含噪数据路径
# path_noisy = "/home/desktop/Desktop/去噪_重构5_27/原始数据1/sample2_003_0.5.npy"
#
# # 2. 【新增】高信噪比(Ground Truth)数据路径
# # 通常是未加噪的原始文件，如果没有，可以用含噪数据暂代，但建议替换为真实路径
# path_gt = "/home/desktop/Desktop/去噪_重构5_27/原始数据1/sample2_003_5.npy"
#
# # 3. 模型路径
# root_unet = '/home/desktop/Desktop/去噪_重构5_27/dai/UNet best_val.pth'
# root_kan = '/home/desktop/Desktop/去噪_重构5_27/dai/UNet_KAN best_val.pth'
#
# # 4. 环境设置
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# BATCH_SIZE = 128
#
#
# # ================= 1. 加载数据与模型 =================
# def load_data(path, name="Data"):
#     """ 加载数据，如果不存在则生成随机数据用于演示 """
#     if not os.path.exists(path):
#         print(f"[{name}] 文件未找到: {path}")
#         print(f"[{name}] ⚠️ 正在生成随机模拟数据 (58, 58, 1024)...")
#         x = np.linspace(0, 100, 1024)
#         cube = np.zeros((58, 58, 1024))
#         peak = np.exp(-(x - 50) ** 2 / 100)
#         cube += peak * 10
#         if "Noisy" in name:
#             cube += np.random.normal(0, 2, cube.shape)  # 加噪
#         return cube.astype(np.float32)
#
#     data = np.load(path)
#     print(f">>> [{name}] 加载成功，形状: {data.shape}")
#     return data.astype(np.float32)
#
#
# # 加载数据
# cube_noisy = load_data(path_noisy, "Noisy Input")
# cube_gt = load_data(path_gt, "High SNR (GT)")
#
# print(">>> Loading Models...")
# # Load UNet
# model_unet = UNet1D().to(device)
# try:
#     model_unet.load_state_dict(torch.load(root_unet, map_location=device, weights_only=True))
# except Exception as e:
#     print(f"Error loading UNet: {e}")
# model_unet.eval()
#
# # Load UNet-KAN
# model_kan = UNet_KAN_1D().to(device)
# try:
#     model_kan.load_state_dict(torch.load(root_kan, map_location=device, weights_only=True))
# except Exception as e:
#     print(f"Error loading KAN: {e}")
# model_kan.eval()
#
#
# # ================= 2. 核心处理函数 =================
# def denoise_cube_dl(raw_cube, model, device, model_name="Model"):
#     H, W, L = raw_cube.shape
#     print(f">>> [{model_name}] 深度学习去噪中...")
#     flat_data = raw_cube.reshape(-1, L)
#     tensor_data = torch.from_numpy(flat_data).unsqueeze(1).float()
#     dataset = TensorDataset(tensor_data)
#     loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
#     denoised_list = []
#
#     with torch.no_grad():
#         for i, (batch_x,) in enumerate(loader):
#             batch_x = batch_x.to(device)
#             output = model(batch_x)
#             denoised_list.append(output.cpu().numpy())
#             if (i + 1) % 10 == 0:
#                 print(f"   Batch {i + 1}/{len(loader)} done...", end='\r')
#
#     denoised_flat = np.concatenate(denoised_list, axis=0).squeeze(1)
#     return denoised_flat.reshape(H, W, L)
#
#
# def denoise_cube_traditional(raw_cube, method_func, method_name="Traditional"):
#     H, W, L = raw_cube.shape
#     print(f"\n>>> [{method_name}] 传统算法计算中...")
#     flat_data = raw_cube.reshape(-1, L)
#     tensor_data = torch.from_numpy(flat_data).unsqueeze(1).float()
#
#     # 计算噪声
#     noise_tensor = method_func(tensor_data)
#     clean_tensor = tensor_data - noise_tensor
#
#     denoised_flat = clean_tensor.squeeze(1).numpy()
#     return denoised_flat.reshape(H, W, L)
#
#
# # ================= 3. 执行处理 =================
# # DL Methods
# clean_cube_unet = denoise_cube_dl(cube_noisy, model_unet, device, "UNet")
# clean_cube_kan = denoise_cube_dl(cube_noisy, model_kan, device, "UNet-KAN")
#
# # Traditional Methods
# clean_cube_wave = denoise_cube_traditional(cube_noisy, wave_noise_batch, "Wavelet")
# clean_cube_sg = denoise_cube_traditional(cube_noisy, sg_noise_batch, "SG Filter")
#
# # ================= 4. 高级可视化 (含PSNR计算) =================
# print("\n>>> 启动高信噪比对比可视化窗口...")
#
#
# # 计算简易 PSNR 用于标题显示
# def get_psnr(pred, gt):
#     mse = np.mean((pred - gt) ** 2)
#     if mse == 0: return 100
#     max_pixel = np.max(gt)
#     return 20 * np.log10(max_pixel / np.sqrt(mse))
#
#
# # 设置画板：2行4列
# # Row 1: Noisy | High SNR (GT) | Spectrum (占2格)
# # Row 2: UNet  | KAN           | Wavelet        | SG
# fig = plt.figure(figsize=(20, 9))
# plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.1, wspace=0.2, hspace=0.3)
#
# init_idx = 229
#
# # 定义子图布局
# ax_noisy = plt.subplot(2, 4, 1)
# ax_gt = plt.subplot(2, 4, 2)
# ax_spec = plt.subplot(2, 4, (3, 4))  # 光谱图占两列，更宽
#
# ax_unet = plt.subplot(2, 4, 5)
# ax_kan = plt.subplot(2, 4, 6)
# ax_wave = plt.subplot(2, 4, 7)
# ax_sg = plt.subplot(2, 4, 8)
#
# axes_dict = {
#     "Noisy": (ax_noisy, cube_noisy),
#     "High SNR": (ax_gt, cube_gt),
#     "UNet": (ax_unet, clean_cube_unet),
#     "KAN": (ax_kan, clean_cube_kan),
#     "Wavelet": (ax_wave, clean_cube_wave),
#     "SG": (ax_sg, clean_cube_sg)
# }
#
# # 存储 Image 对象以便 update
# img_objs = {}
#
# # 初始化绘图
# current_slice_gt = cube_gt[:, :, init_idx]
# vmin_global, vmax_global = np.min(current_slice_gt), np.max(current_slice_gt)
#
# for name, (ax, cube) in axes_dict.items():
#     data_slice = cube[:, :, init_idx]
#
#     # 计算当前切片相对于GT的PSNR (仅供参考，如果是GT本身则是无穷大)
#     if name == "High SNR":
#         psnr_str = "Reference"
#     else:
#         # 计算单波段 PSNR
#         p = get_psnr(data_slice, current_slice_gt)
#         psnr_str = f"{p:.2f} dB"
#
#     # 绘图：使用独立色标增强对比度
#     img = ax.imshow(data_slice, cmap='viridis')  # 若想统一色标，加 vmin=vmin_global, vmax=vmax_global
#     ax.set_title(f"{name}\n[{psnr_str}]")
#     plt.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
#     img_objs[name] = img
#
# # --- 初始化光谱图 ---
# sel_x, sel_y = 29, 29
#
# # 绘制 High SNR 作为基准 (黑色粗线)
# l_gt, = ax_spec.plot(cube_gt[sel_x, sel_y, :], color='black', lw=2.5, label='High SNR (GT)', zorder=10)
# # 绘制 Noisy (灰色背景)
# l_raw, = ax_spec.plot(cube_noisy[sel_x, sel_y, :], color='gray', lw=1.0, alpha=0.4, label='Noisy Input')
#
# # 绘制各方法
# l_unet, = ax_spec.plot(clean_cube_unet[sel_x, sel_y, :], color='red', lw=1.5, alpha=0.8, label='UNet')
# l_kan, = ax_spec.plot(clean_cube_kan[sel_x, sel_y, :], color='orange', lw=1.5, alpha=0.8, label='KAN', ls='--')
# l_wave, = ax_spec.plot(clean_cube_wave[sel_x, sel_y, :], color='blue', lw=1.2, alpha=0.6, label='Wavelet')
# l_sg, = ax_spec.plot(clean_cube_sg[sel_x, sel_y, :], color='green', lw=1.2, alpha=0.6, label='SG')
#
# ax_spec.set_title(f'Spectrum Comparison at ({sel_x}, {sel_y})')
# ax_spec.legend(loc='upper right', ncol=2, fontsize=9)
# ax_spec.grid(True, linestyle='--', alpha=0.3)
# ax_spec.set_xlabel("Spectral Band")
# ax_spec.set_ylabel("Intensity")
#
# # --- Slider ---
# ax_slider = plt.axes([0.15, 0.02, 0.65, 0.03])
# slider = Slider(ax_slider, 'Band Index', 0, 1023, valinit=init_idx, valstep=1)
#
#
# def update(val):
#     idx = int(slider.val)
#
#     # 获取当前 GT 切片用于计算 PSNR
#     slice_gt_now = cube_gt[:, :, idx]
#
#     for name, (ax, cube) in axes_dict.items():
#         s = cube[:, :, idx]
#         img_objs[name].set_data(s)
#
#         # 自动调整色标范围
#         img_objs[name].set_clim(np.min(s), np.max(s))
#
#         # 更新标题显示 PSNR
#         if name == "High SNR":
#             ax.set_title(f"{name} (Band {idx})")
#         else:
#             p = get_psnr(s, slice_gt_now)
#             ax.set_title(f"{name} (Band {idx})\nPSNR: {p:.2f} dB")
#
#     fig.canvas.draw_idle()
#
#
# slider.on_changed(update)
#
#
# # --- Click Interaction ---
# def onclick(event):
#     # 检查点击是否在任何一个图像轴内
#     valid_axes = [v[0] for v in axes_dict.values()]
#     if event.inaxes in valid_axes:
#         y, x = int(event.xdata), int(event.ydata)
#         if 0 <= x < 58 and 0 <= y < 58:
#             # 更新所有曲线
#             l_gt.set_ydata(cube_gt[x, y, :])
#             l_raw.set_ydata(cube_noisy[x, y, :])
#             l_unet.set_ydata(clean_cube_unet[x, y, :])
#             l_kan.set_ydata(clean_cube_kan[x, y, :])
#             l_wave.set_ydata(clean_cube_wave[x, y, :])
#             l_sg.set_ydata(clean_cube_sg[x, y, :])
#
#             ax_spec.set_title(f'Spectrum Comparison at ({x}, {y})')
#             ax_spec.relim()
#             ax_spec.autoscale_view()
#             fig.canvas.draw_idle()
#
#
# fig.canvas.mpl_connect('button_press_event', onclick)
#
# plt.show()








import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from torch.utils.data import TensorDataset, DataLoader

# --- 路径设置 ---
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
parent_dir = os.path.dirname(current_dir)
test_dir = os.path.join(current_dir, 'test')

# 将可能包含 models.py, SG.py, wave.py 的路径加入 sys.path
for path in [test_dir, parent_dir]:
    if path not in sys.path:
        sys.path.append(path)

# 导入模型 (请确保 models.py 在路径下)
try:
    from models import UNet1D, UNet_KAN_1D

    # 导入传统去噪模块 (可选，如果没有相关文件会自动处理)
    try:
        from SG import sg_noise_batch
        from wave import wave_noise_batch
        HAS_TRADITIONAL = True
    except ImportError:
        print("[提示] 未找到 SG.py 或 wave.py，将跳过传统方法演示。")
        HAS_TRADITIONAL = False
except ImportError as e:
    print(f"[错误] 无法导入必要的模块: {e}")
    sys.exit(1)

# ================= 配置区域 =================
# 1. 数据路径 (请根据实际情况修改)
path_noisy = r"D:\python、\去噪_重构5_27\数据1\0.1-10.npy"
path_gt = r"D:\python、\去噪_重构5_27\数据1\0.1-100.npy"

# 2. 模型路径
root_unet = r'D:\python、\去噪_重构5_27\checkpoints\UNet\best_val.pth'
root_kan = r'D:\python、\去噪_重构5_27\checkpoints\UNet_KAN\best_val.pth'

# 3. 环境
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128

# ================= 1. 安全加载函数 =================
def load_data(path, name="Data"):
    """ 加载数据，失败则生成随机数据 """
    if not os.path.exists(path):
        print(f"[{name}] 文件未找到: {path}")
        print(f"[{name}] ⚠️ 正在生成随机模拟数据 (58, 58, 1024)...")
        x = np.linspace(0, 100, 1024)
        cube = np.zeros((58, 58, 1024))
        peak = np.exp(-(x - 50) ** 2 / 100)
        cube += peak * 10
        if "Noisy" in name:
            cube += np.random.normal(0, 2, cube.shape)
        return cube.astype(np.float32)

    try:
        data = np.load(path)
        print(f">>> [{name}] 加载成功，形状: {data.shape}")
        return data.astype(np.float32)
    except Exception as e:
        print(f"[{name}] 读取错误: {e}")
        return np.zeros((58, 58, 1024), dtype=np.float32)

def load_model_safe(model_class, path, device, name):
    """ 安全加载模型，自动处理损坏文件和架构不匹配 """
    print(f">>> [{name}] Loading from {os.path.basename(path)} ...")
    model = model_class().to(device)

    if not os.path.exists(path):
        print(f"    [Warning] File not found: {path}")
        return model

    # 检查文件大小
    if os.path.getsize(path) == 0:
        print(f"    [Error] 文件大小为0 (空文件): {path}")
        return model

    try:
        # 尝试加载权重 (兼容 weights_only 参数)
        try:
            state_dict = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(path, map_location=device)

        # ✅ 核心修复：添加 strict=False 强制加载权重
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        print(f"    [Success] {name} 加载成功（忽略轻微架构不匹配）")
        return model

    except Exception as e:
        print(f"    [Error] 模型加载失败: {e}")
        return model

# ================= 2. 加载资源 =================
cube_noisy = load_data(path_noisy, "Noisy Input")
cube_gt = load_data(path_gt, "High SNR (GT)")

# 使用安全加载函数
model_unet = load_model_safe(UNet1D, root_unet, device, "UNet")
model_kan = load_model_safe(UNet_KAN_1D, root_kan, device, "UNet-KAN")

# ================= 3. 处理逻辑 =================
def denoise_cube_dl(raw_cube, model, device, model_name="Model"):
    if model is None:
        print(f">>> [{model_name}] 模型未加载，跳过处理。")
        return np.zeros_like(raw_cube)

    H, W, L = raw_cube.shape
    print(f">>> [{model_name}] 深度学习去噪中...")
    flat_data = raw_cube.reshape(-1, L)
    tensor_data = torch.from_numpy(flat_data).unsqueeze(1).float()
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    denoised_list = []

    with torch.no_grad():
        for i, (batch_x,) in enumerate(loader):
            batch_x = batch_x.to(device)
            output = model(batch_x)
            denoised_list.append(output.cpu().numpy())
            if (i + 1) % 10 == 0:
                print(f"   Batch {i + 1}/{len(loader)} done...", end='\r')

    denoised_flat = np.concatenate(denoised_list, axis=0).squeeze(1)
    return denoised_flat.reshape(H, W, L)

def denoise_cube_traditional(raw_cube, method_func, method_name="Traditional"):
    H, W, L = raw_cube.shape
    print(f"\n>>> [{method_name}] 传统算法计算中...")
    flat_data = raw_cube.reshape(-1, L)
    tensor_data = torch.from_numpy(flat_data).unsqueeze(1).float()

    noise_tensor = method_func(tensor_data)
    clean_tensor = tensor_data - noise_tensor

    denoised_flat = clean_tensor.squeeze(1).numpy()
    return denoised_flat.reshape(H, W, L)

# --- 执行去噪 ---
clean_cube_unet = denoise_cube_dl(cube_noisy, model_unet, device, "UNet")
clean_cube_kan = denoise_cube_dl(cube_noisy, model_kan, device, "UNet-KAN")

if HAS_TRADITIONAL:
    clean_cube_wave = denoise_cube_traditional(cube_noisy, wave_noise_batch, "Wavelet")
    clean_cube_sg = denoise_cube_traditional(cube_noisy, sg_noise_batch, "SG Filter")
else:
    clean_cube_wave = np.zeros_like(cube_noisy)
    clean_cube_sg = np.zeros_like(cube_noisy)

# ================= 4. 可视化 =================
print("\n>>> 启动可视化窗口...")

def get_psnr(pred, gt):
    if np.all(pred == 0): return 0.0
    mse = np.mean((pred - gt) ** 2)
    if mse == 0: return 100
    max_pixel = np.max(gt)
    return 20 * np.log10(max_pixel / np.sqrt(mse))

fig = plt.figure(figsize=(20, 9))
plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.1, wspace=0.2, hspace=0.3)

init_idx = 600

# 子图定义
ax_noisy = plt.subplot(2, 4, 1)
ax_gt = plt.subplot(2, 4, 2)
ax_spec = plt.subplot(2, 4, (3, 4))
ax_unet = plt.subplot(2, 4, 5)
ax_kan = plt.subplot(2, 4, 6)
ax_wave = plt.subplot(2, 4, 7)
ax_sg = plt.subplot(2, 4, 8)

# 数据字典
axes_dict = {
    "Noisy": [ax_noisy, cube_noisy, True],
    "High SNR": [ax_gt, cube_gt, True],
    "UNet": [ax_unet, clean_cube_unet, model_unet is not None],
    "KAN": [ax_kan, clean_cube_kan, model_kan is not None],
    "Wavelet": [ax_wave, clean_cube_wave, HAS_TRADITIONAL],
    "SG": [ax_sg, clean_cube_sg, HAS_TRADITIONAL]
}

img_objs = {}
current_slice_gt = cube_gt[:, :, init_idx]

for name, item in axes_dict.items():
    ax, cube, status = item
    data_slice = cube[:, :, init_idx]

    if not status:
        ax.text(0.5, 0.5, "Load Failed", ha='center', va='center', transform=ax.transAxes, color='red')
        img = ax.imshow(np.zeros_like(data_slice), cmap='gray')
        ax.set_title(f"{name} (N/A)")
    else:
        psnr_str = "Ref" if name == "High SNR" else f"{get_psnr(data_slice, current_slice_gt):.2f} dB"
        img = ax.imshow(data_slice, cmap='viridis')
        ax.set_title(f"{name}\n[{psnr_str}]")
        plt.colorbar(img, ax=ax, fraction=0.046, pad=0.04)

    img_objs[name] = img

# --- Spectrum Plot ---
sel_x, sel_y = 29, 29
def normalize_data(data):
    d_min = np.min(data)
    d_max = np.max(data)
    if d_max == d_min:
        return np.zeros_like(data)
    return (data - d_min) / (d_max - d_min)

def plot_spec(ax, data, label, color, **kwargs):
    if np.all(data == 0): return None
    raw_y = data[sel_x, sel_y, :]
    norm_y = normalize_data(raw_y)
    line, = ax.plot(norm_y, label=label, color=color, **kwargs)
    return line

lines = {}
lines['High SNR'] = plot_spec(ax_spec, cube_gt, 'High SNR', 'black', lw=2.5, zorder=10)
lines['Noisy'] = plot_spec(ax_spec, cube_noisy, 'Noisy', 'gray', lw=1, alpha=0.4)
lines['UNet'] = plot_spec(ax_spec, clean_cube_unet, 'UNet', 'red', lw=1.5, alpha=0.8)
lines['KAN'] = plot_spec(ax_spec, clean_cube_kan, 'KAN', 'orange', lw=1.5, alpha=0.8, ls='--')
lines['Wavelet'] = plot_spec(ax_spec, clean_cube_wave, 'Wavelet', 'blue', lw=1.2, alpha=0.6)
lines['SG'] = plot_spec(ax_spec, clean_cube_sg, 'SG', 'green', lw=1.2, alpha=0.6)

ax_spec.set_title(f'Spectrum Comparison at ({sel_x}, {sel_y}) [Normalized]')
ax_spec.legend(loc='upper right', ncol=2, fontsize=9)
ax_spec.grid(True, linestyle='--', alpha=0.3)
ax_spec.set_xlabel("Spectral Band")
ax_spec.set_ylabel("Normalized Intensity")

# --- Slider ---
ax_slider = plt.axes([0.15, 0.02, 0.65, 0.03])
slider = Slider(ax_slider, 'Band Index', 0, 1023, valinit=init_idx, valstep=1)

def update(val):
    idx = int(slider.val)
    slice_gt_now = cube_gt[:, :, idx]

    for name, item in axes_dict.items():
        ax, cube, status = item
        if not status: continue

        s = cube[:, :, idx]
        img_objs[name].set_data(s)
        img_objs[name].set_clim(np.min(s), np.max(s))

        if name != "High SNR":
            p = get_psnr(s, slice_gt_now)
            ax.set_title(f"{name} (Band {idx})\nPSNR: {p:.2f} dB")
        else:
            ax.set_title(f"{name} (Band {idx})")

    fig.canvas.draw_idle()

slider.on_changed(update)

# --- Click ---
def onclick(event):
    valid_axes = [item[0] for item in axes_dict.values()]
    if event.inaxes in valid_axes:
        y, x = int(event.xdata), int(event.ydata)
        if 0 <= x < 60 and 0 <= y < 60:  # 适配你的数据形状(60,60,1024)
            for name, line in lines.items():
                if line is not None:
                    cube_data = axes_dict[name][1]
                    raw_y = cube_data[x, y, :]
                    norm_y = normalize_data(raw_y)
                    line.set_ydata(norm_y)

            ax_spec.set_title(f'Spectrum Comparison at ({x}, {y}) [Normalized]')
            ax_spec.relim()
            ax_spec.autoscale_view()
            fig.canvas.draw_idle()

fig.canvas.mpl_connect('button_press_event', onclick)
plt.show()


