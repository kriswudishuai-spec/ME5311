% ==========================================
% 1. 加载数据
% ==========================================
nx = 64;
ny = 64;
nt = 15000;

disp('正在加载数据...');
data = load('vector_64.mat');
vector = data.vector; % 形状应为 [15000, 64, 64, 2]
fprintf('Loaded data with shape: [%s]\n', num2str(size(vector)));

% ==========================================
% 2. 数据预处理与重塑 (Reshape)
% ==========================================
disp('正在重塑数据矩阵并去均值...');
% 原始数据是 [时间, Y, X, 分量]。
% 为了提取空间快照，我们把时间维度移到最后：变为 [Y, X, 分量, 时间]
V_perm = permute(vector, [2, 3, 4, 1]); 

% 将空间维度展平，构建快照矩阵 A。形状变为 [8192, 15000]
% A 的每一列都是一个特定时间点的完整系统状态
A = reshape(V_perm, [ny * nx * 2, nt]);

% 计算时间平均值并减去，提取波动矩阵 (Fluctuations)
A_mean = mean(A, 2);
A_fluc = A - A_mean;

% ==========================================
% 3. 奇异值分解 SVD (Week 1 核心内容)
% ==========================================
disp('正在执行经济型 SVD 分解 (可能需要十几秒)...');
% 使用 'econ' 参数极大地节省内存和计算时间
[U, S, V_t] = svd(A_fluc, 'econ');

% 计算奇异值的能量占比 (Cumulative Energy)
sigmas = diag(S);
energy = sigmas.^2 / sum(sigmas.^2);
cumulative_energy = cumsum(energy);

% ==========================================
% 4. 空间主导模态提取与 2D FFT (Week 2 核心内容)
% ==========================================
disp('正在进行二维空间傅里叶变换...');
% 取出第一主导空间模态 U1 (第一列)，并恢复为二维物理网格形状
U1 = U(:, 1);
U1_spatial = reshape(U1, [ny, nx, 2]);
U1_x = U1_spatial(:, :, 1); % 提取 X 分量进行分析

% 对 U1_x 进行 2D FFT，寻找空间周期性强迫的特征波数
fft2_U1_x = fftshift(fft2(U1_x));
spatial_psd = abs(fft2_U1_x).^2;

% ==========================================
% 5. 时间演化系数分析与 1D FFT (Week 2 核心内容)
% ==========================================
disp('正在进行一维时间傅里叶变换...');
v1 = V_t(:, 1); % 第一空间模态对应的时间系数 v1(t)

dt = 0.2; % 采样时间间隔
Fs = 1 / dt; % 采样频率

% 对 v1(t) 进行 1D FFT，计算单侧功率谱密度 (PSD)
Y = fft(v1);
P2 = abs(Y / nt).^2; % 双侧频谱
P1 = P2(1:floor(nt/2)+1); % 单侧频谱
P1(2:end-1) = 2 * P1(2:end-1);
freqs_t = Fs * (0:(nt/2)) / nt;

% ==========================================
% 6. 绘制并保存结果图 (符合只允许 1 张 Figure 的要求)
% ==========================================
disp('正在生成并保存图表...');
fig = figure('Position', [100, 100, 1000, 800], 'Color', 'w');

% (a) SVD 能量截断曲线
subplot(2, 2, 1);
plot(1:50, cumulative_energy(1:50), 'ko-', 'MarkerSize', 4, 'MarkerFaceColor', 'k');
yline(0.9, 'r--', '90% Energy', 'LineWidth', 1.5);
title('(a) Cumulative Energy of Singular Values');
xlabel('Mode Index r');
ylabel('Cumulative Energy');
grid on;

% (b) 第一主导空间模态 (X分量)
subplot(2, 2, 2);
imagesc(U1_x);
colormap(gca, 'jet'); % 使用 jet 更好地凸显正负值差异
colorbar;
set(gca, 'YDir', 'normal'); % 翻转 Y 轴使得原点在左下角
title('(b) Dominant Spatial Mode U_1 (X-component)');

% (c) 空间二维功率谱 2D FFT
subplot(2, 2, 3);
% 加一个小常数 1e-10 防止 log10(0) 报错
imagesc(log10(spatial_psd + 1e-10));
colormap(gca, 'parula');
colorbar;
set(gca, 'YDir', 'normal');
title('(c) 2D Spatial FFT of U_1 (Log PSD)');

% (d) 时间系数 1D FFT
subplot(2, 2, 4);
plot(freqs_t, P1, 'b', 'LineWidth', 1.5);
title('(d) Temporal FFT of Coefficient v_1(t)');
xlabel('Frequency (Hz)');
ylabel('Power Spectral Density');
xlim([0, 0.5]); % 缩放 X 轴以看清低频主导峰值
grid on;

% 使用高保真矢量格式导出为 PDF
exportgraphics(fig, 'Project1_Figure.pdf', 'ContentType', 'vector');
disp('完成！图像已保存为 Project1_Figure.pdf');