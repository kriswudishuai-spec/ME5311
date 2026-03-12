import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 加载数据与预处理
# ==========================================
print("Loading dataset...")
# 数据形状为 (15000, 64, 64, 2)
vectors = np.load('vector_64.npy') 
nt, ny, nx, nc = vectors.shape
dt = 0.2  # 采样时间间隔

# 构建快照矩阵 A
# 将空间维度(ny, nx)和分量(nc)展平，形状变为 (15000, 8192)
# 然后转置为 (8192, 15000)，使得每一列是一个时间点的完整系统状态
A = vectors.reshape(nt, ny * nx * nc).T

# 减去时间平均值，提取波动矩阵（有助于更清晰地进行POD/PCA分析）
A_mean = np.mean(A, axis=1, keepdims=True)
A_fluc = A - A_mean

# ==========================================
# 2. 奇异值分解 (SVD) - 提取主导空间结构
# ==========================================
print("Performing economy SVD (this may take a minute on a ~1GB array)...")
U, S, Vt = np.linalg.svd(A_fluc, full_matrices=False)

# 计算能量累积占比 (Cumulative Energy)
energy = S**2 / np.sum(S**2)
cumulative_energy = np.cumsum(energy)

# ==========================================
# 3. 空间谱分析 (2D FFT) - 寻找空间周期性驱动
# ==========================================
# 提取第一主导空间模态 U1，并重塑回二维物理空间网格 (64, 64, 2)
U1_spatial = U[:, 0].reshape(ny, nx, nc)
U1_x = U1_spatial[:, :, 0] # 这里我们选取X分量进行分析

# 对 U1_x 进行二维空间傅里叶变换
fft2_U1_x = np.fft.fft2(U1_x)
fft2_U1_x_shifted = np.fft.fftshift(fft2_U1_x)
spatial_psd = np.abs(fft2_U1_x_shifted)**2

# ==========================================
# 4. 时间谱分析 (1D FFT) - 分析时间动态
# ==========================================
V = Vt.T # 时间系数矩阵形状 (15000, 8192)
v1 = V[:, 0] # 第一主导模态随时间演化的系数

# 对时间系数进行一维傅里叶变换
fft_v1 = np.fft.fft(v1)
freqs_t = np.fft.fftfreq(nt, d=dt)
temporal_psd = np.abs(fft_v1)**2

# 仅保留正频率部分用于绘图
pos_mask = freqs_t > 0
freqs_t_pos = freqs_t[pos_mask]
temporal_psd_pos = temporal_psd[pos_mask]

# ==========================================
# 5. 绘制唯一的全局图表 (4个子图拼装)
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# (a) SVD 能量截断曲线
axs[0, 0].plot(cumulative_energy[:50], 'ko-', markersize=4)
axs[0, 0].axhline(y=0.9, color='r', linestyle='--', label='90% Energy')
axs[0, 0].set_title('(a) Cumulative Energy of Singular Values')
axs[0, 0].set_xlabel('Mode Index $r$')
axs[0, 0].set_ylabel('Cumulative Energy')
axs[0, 0].legend()
axs[0, 0].grid(True)

# (b) 第一主导空间模态结构
im1 = axs[0, 1].imshow(U1_x, cmap='RdBu', origin='lower')
axs[0, 1].set_title('(b) Dominant Spatial Mode $U_1$ (X-component)')
fig.colorbar(im1, ax=axs[0, 1])

# (c) 空间二维功率谱 (揭示外部强制的特定波数)
# 使用对数坐标使峰值更明显
im2 = axs[1, 0].imshow(np.log10(spatial_psd + 1e-10), cmap='viridis', origin='lower')
axs[1, 0].set_title('(c) 2D Spatial FFT of $U_1$ (Log PSD)')
fig.colorbar(im2, ax=axs[1, 0])

# (d) 第一时间系数的频谱
axs[1, 1].plot(freqs_t_pos, temporal_psd_pos, 'b')
axs[1, 1].set_title('(d) Temporal FFT of Coefficient $v_1(t)$')
axs[1, 1].set_xlabel('Frequency (Hz)')
axs[1, 1].set_ylabel('Power Spectral Density')
axs[1, 1].set_xlim(0, 1) # 根据实际跑出来的峰值，你可以缩小这个范围以放大峰值
axs[1, 1].grid(True)

plt.tight_layout()
plt.savefig('Project1_Figure.pdf', dpi=300)
plt.show()