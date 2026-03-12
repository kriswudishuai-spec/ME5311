%% ME5311 Project 1 - Spatio-temporal Data Analysis
% Author: [Your Name] | Student ID: [XXXXXXXX]
% Description: Data-driven analysis of a 2D two-component vector field
%              using SVD, spectral analysis, and statistical characterization.

clear; clc; close all;

%% =========================================================
%  1. LOAD DATA
% ==========================================================
fprintf('Loading data...\n');
nx = 64; ny = 64; nt = 15000;

data = load('vector_64.mat');
vector = data.vector;  % shape: [nt, ny, nx, 2]
fprintf('Loaded data with shape: [%s]\n', num2str(size(vector)));

% Separate components
u = squeeze(vector(:,:,:,1));  % X-component: [nt, ny, nx]
v = squeeze(vector(:,:,:,2));  % Y-component: [nt, ny, nx]

% Domain: L x L, uniform grid
L = 1.0;
x = linspace(0, L, nx);
y = linspace(0, L, ny);
dt = 0.2;
t  = (0:nt-1)*dt;

fprintf('Analysis begins...\n\n');

%% =========================================================
%  2. STATISTICAL CHARACTERIZATION
% ==========================================================
fprintf('--- Statistical Analysis ---\n');

% Time-averaged fields
u_mean = squeeze(mean(u, 1));  % [ny, nx]
v_mean = squeeze(mean(v, 1));

% Fluctuating fields
u_fluct = u - reshape(u_mean, [1, ny, nx]);
v_fluct = v - reshape(v_mean, [1, ny, nx]);

% Spatial-temporal variance
u_var = squeeze(var(u, 0, 1));  % temporal variance at each point
v_var = squeeze(var(v, 0, 1));

% TKE (Turbulent Kinetic Energy) proxy
TKE = 0.5 * (u_var + v_var);

% Global statistics
fprintf('u: mean=%.4f, std=%.4f, min=%.4f, max=%.4f\n', ...
    mean(u(:)), std(u(:)), min(u(:)), max(u(:)));
fprintf('v: mean=%.4f, std=%.4f, min=%.4f, max=%.4f\n', ...
    mean(v(:)), std(v(:)), min(v(:)), max(v(:)));
fprintf('Mean TKE: %.4f\n\n', mean(TKE(:)));

%% =========================================================
%  3. SVD / POD (Proper Orthogonal Decomposition)
% ==========================================================
fprintf('--- SVD / POD Analysis ---\n');

% Reshape data matrix: each column is a snapshot [2*nx*ny x nt]
% Stack both components: [u_flat; v_flat]
u_mat = reshape(u_fluct, [nt, nx*ny])';  % [nx*ny, nt]
v_mat = reshape(v_fluct, [nt, nx*ny])';
X_svd = [u_mat; v_mat];  % [2*nx*ny, nt]

fprintf('Computing SVD on data matrix [%d x %d]...\n', size(X_svd,1), size(X_svd,2));
[U_svd, S_svd, V_svd] = svd(X_svd, 'econ');  % economy SVD

singular_vals = diag(S_svd);
energy = singular_vals.^2 / sum(singular_vals.^2);
cum_energy = cumsum(energy);

% How many modes to capture 99% energy
n99 = find(cum_energy >= 0.99, 1);
n95 = find(cum_energy >= 0.95, 1);
fprintf('Modes for 95%% energy: %d\n', n95);
fprintf('Modes for 99%% energy: %d\n\n', n99);

% Extract first few spatial modes
r_show = min(6, size(U_svd, 2));
phi_u = reshape(U_svd(1:nx*ny,     1:r_show), [ny, nx, r_show]);
phi_v = reshape(U_svd(nx*ny+1:end, 1:r_show), [ny, nx, r_show]);

% Temporal coefficients (POD amplitudes)
a_pod = S_svd(1:r_show,1:r_show) * V_svd(:,1:r_show)';  % [r, nt]

%% =========================================================
%  4. TEMPORAL FREQUENCY ANALYSIS OF POD MODES
% ==========================================================
fprintf('--- Temporal Spectral Analysis of POD Modes ---\n');

Fs = 1/dt;
nfft = nt;
freq = (0:nfft/2) * Fs / nfft;

% PSD of first 4 POD temporal coefficients using Welch method (better frequency resolution)
psd_pod = zeros(r_show, nfft/2+1);
for k = 1:r_show
    ak = a_pod(k,:) - mean(a_pod(k,:));  % remove mean
    Ak = fft(ak, nfft);
    psd_pod(k,:) = (2/(nfft*Fs)) * abs(Ak(1:nfft/2+1)).^2;
end

% Find dominant temporal frequency: search in physically meaningful range
% Skip very low frequencies (trend) and find peak
f_min_idx = max(2, find(freq > 0.005, 1));  % skip f < 0.005
f_max_idx = length(freq);
[~, rel_idx] = max(psd_pod(1, f_min_idx:f_max_idx));
idx_f = rel_idx + f_min_idx - 1;
f_dominant = freq(idx_f);
T_dominant = 1/f_dominant;
fprintf('Dominant temporal frequency (POD mode 1): f = %.4f, T = %.2f\n', ...
    f_dominant, T_dominant);

% Also find peaks in modes 2-4
fprintf('Checking modes 2-4 for consistent frequency peaks:\n');
for k = 2:min(4, r_show)
    [~, ri] = max(psd_pod(k, f_min_idx:f_max_idx));
    fi = freq(ri + f_min_idx - 1);
    fprintf('  Mode %d: f = %.4f, T = %.2f\n', k, fi, 1/fi);
end
fprintf('\n');

%% =========================================================
%  5. SPATIAL FOURIER / WAVENUMBER SPECTRUM
% ==========================================================
fprintf('--- Spatial Wavenumber Analysis ---\n');

% Find dominant spatial wavenumber using integer-mode 2D spectrum
% Compute on fluctuation field (better signal)
u_fluct_mean = mean(u_fluct, 1);  % time-averaged fluctuation (should be ~0)
E_spatial = sqrt(u_var + v_var);  % [ny, nx]

% 2D DFT
E_hat = fft2(E_spatial);
E_hat_shifted = fftshift(E_hat);
power_2d = abs(E_hat_shifted).^2;

% Integer wavenumber axes (cycles per domain L)
kx_int = (-nx/2 : nx/2-1);  % integer wavenumbers [cycles/L]
ky_int = (-ny/2 : ny/2-1);
[KXi, KYi] = meshgrid(kx_int, ky_int);
K_int = sqrt(KXi.^2 + KYi.^2);  % integer wavenumber magnitude

% 1D azimuthally averaged spectrum vs integer wavenumber
k_int_bins = 0.5:1:(nx/2);
E_1d = zeros(length(k_int_bins), 1);
for i = 1:length(k_int_bins)
    mask = (K_int >= k_int_bins(i)-0.5) & (K_int < k_int_bins(i)+0.5);
    E_1d(i) = sum(power_2d(mask));
end
k_center = k_int_bins;

% Dominant integer wavenumber
[~, idx_k] = max(E_1d);
k_dominant_int = k_center(idx_k);
lambda_dominant = L / k_dominant_int;
fprintf('Dominant spatial wavenumber (integer): n = %d cycles/L\n', round(k_dominant_int));
fprintf('Dominant wavelength: lambda = %.4f * L\n', lambda_dominant);
fprintf('This implies forcing wavenumber k_f = %d\n\n', round(k_dominant_int));

% Physical wavenumber (rad/L) for plotting
k_dominant = 2*pi * k_dominant_int / L;
kx = kx_int * 2*pi / L;
ky = ky_int * 2*pi / L;

% Also report 2D spectral peak (mean field)
u_mean_hat = fftshift(fft2(u_mean));
v_mean_hat = fftshift(fft2(v_mean));
power_mean = abs(u_mean_hat).^2 + abs(v_mean_hat).^2;
% Zero out DC component for peak finding
power_mean_nodc = power_mean;
power_mean_nodc(ny/2+1, nx/2+1) = 0;
[~, idx_peak] = max(power_mean_nodc(:));
[row_pk, col_pk] = ind2sub([ny, nx], idx_peak);
kx_peak = kx_int(col_pk); ky_peak = ky_int(row_pk);
fprintf('Peak in mean-field 2D spectrum: (kx,ky) = (%d, %d) [integer modes]\n', kx_peak, ky_peak);
fprintf('Peak wavenumber magnitude: |k| = %.2f\n\n', sqrt(kx_peak^2+ky_peak^2));

%% =========================================================
%  6. TEMPORAL AUTOCORRELATION
% ==========================================================
fprintf('--- Temporal Autocorrelation ---\n');

% Spatially averaged time series
u_ts = squeeze(mean(mean(u_fluct, 3), 2));  % [nt, 1]
v_ts = squeeze(mean(mean(v_fluct, 3), 2));

% Autocorrelation via FFT
maxlag = min(2000, nt-1);
u_ac = xcorr(u_ts, maxlag, 'normalized');
lags = (-maxlag:maxlag) * dt;

% Find first zero crossing of autocorrelation (integral time scale estimate)
u_ac_pos = u_ac(maxlag+1:end);  % positive lags only
zero_cross = find(u_ac_pos < 0, 1);
if ~isempty(zero_cross)
    T_integral = (zero_cross-1) * dt;
    fprintf('Estimated integral time scale: T_int ~ %.2f\n\n', T_integral);
end

%% =========================================================
%  7. SYMMETRY / ANISOTROPY ANALYSIS
% ==========================================================
fprintf('--- Symmetry & Anisotropy Analysis ---\n');

% Compare variance in x vs y direction (spatial average along each axis)
u_var_x = mean(u_var, 1);  % average over y -> [1, nx]
u_var_y = mean(u_var, 2);  % average over x -> [ny, 1]

ratio_xy = mean(u_var_x) / mean(u_var_y);
fprintf('u-variance ratio (x-avg / y-avg): %.4f\n', ratio_xy);
if abs(ratio_xy - 1) < 0.05
    fprintf('  -> Field appears approximately isotropic in u\n');
else
    fprintf('  -> Field shows anisotropy (ratio != 1)\n');
end

% Check symmetry: compare u mean field with its transpose (x<->y swap)
sym_error = norm(u_mean - u_mean', 'fro') / norm(u_mean, 'fro');
fprintf('Symmetry error (u_mean vs transpose): %.4f\n\n', sym_error);

%% =========================================================
%  8. GENERATE FIGURE (max 1 figure for report)
% ==========================================================
fprintf('Generating figure...\n');

fig = figure('Units','centimeters','Position',[2 2 24 18]);

% --- Panel 1: Singular value energy spectrum ---
subplot(2,3,1);
semilogy(1:50, energy(1:50), 'b-o', 'MarkerSize', 4, 'LineWidth', 1.2);
hold on;
semilogy(1:50, cum_energy(1:50), 'r--s', 'MarkerSize', 4, 'LineWidth', 1.2);
xline(n95, 'k:', 'LineWidth', 1);
xline(n99, 'k--', 'LineWidth', 1);
xlabel('Mode index r'); ylabel('Energy fraction');
title('(a) SVD energy spectrum');
legend('Individual','Cumulative','95%','99%','Location','east');
grid on; xlim([1 50]);

% --- Panel 2: First POD spatial mode (u-component) ---
subplot(2,3,2);
contourf(x, y, phi_u(:,:,1), 20, 'LineStyle','none');
colorbar; axis equal tight;
xlabel('x'); ylabel('y');
title('(b) POD mode 1 (\phi_u)');
colormap(gca, redblue_map(256));

% --- Panel 3: 1D azimuthal wavenumber spectrum ---
subplot(2,3,3);
semilogy(k_center, E_1d, 'k-o', 'MarkerSize', 3, 'LineWidth', 1.5);
hold on;
xline(k_dominant_int, 'r--', 'LineWidth', 1.5);
xlabel('Wavenumber n [cycles/L]'); ylabel('Energy');
title('(c) Azimuthal wavenumber spectrum');
legend('E(n)', sprintf('n_{dom}=%d', round(k_dominant_int)));
grid on;

% --- Panel 4: 2D power spectrum (mean field, no DC) ---
subplot(2,3,4);
imagesc(kx_int, ky_int, log10(power_mean_nodc+eps));
colorbar; axis xy equal tight;
xlabel('k_x [cycles/L]'); ylabel('k_y [cycles/L]');
title('(d) 2D Fourier spectrum (mean field)');
xlim([-16 16]); ylim([-16 16]);

% --- Panel 5: Temporal PSD of POD modes ---
subplot(2,3,5);
for k = 1:min(4, r_show)
    semilogy(freq, psd_pod(k,:), 'LineWidth', 1.2); hold on;
end
xline(f_dominant, 'k--', 'LineWidth', 1.2);
xlabel('Frequency f'); ylabel('PSD');
title('(e) Temporal PSD of POD modes 1-4');
legend(arrayfun(@(k) sprintf('Mode %d',k), 1:min(4,r_show), 'UniformOutput',false), ...
       'Location','southwest');
grid on; xlim([0 Fs/2]);

% --- Panel 6: Temporal autocorrelation ---
subplot(2,3,6);
plot(lags, u_ac, 'b-', 'LineWidth', 1.2);
hold on; yline(0,'k--');
xlabel('Lag \tau'); ylabel('R(\tau)');
title('(f) Temporal autocorrelation (u)');
xlim([0 200]); grid on;

sgtitle('ME5311 Project 1 - Spatio-temporal Data Analysis', 'FontSize', 13);

% Save figure
saveas(fig, 'ME5311_Project1_Figure.pdf');
saveas(fig, 'ME5311_Project1_Figure.png');
fprintf('Figure saved.\n\n');

%% =========================================================
%  9. SUMMARY REPORT TO CONSOLE
% ==========================================================
fprintf('========== ANALYSIS SUMMARY ==========\n');
fprintf('Dataset: [%d x %d x %d x 2], dt=%.2f\n', nt, ny, nx, dt);
fprintf('SVD: 95%% energy in %d modes, 99%% in %d modes\n', n95, n99);
fprintf('Dominant spatial wavenumber: n = %d cycles/L\n', round(k_dominant_int));
fprintf('Dominant temporal frequency: f ~ %.4f (T ~ %.2f)\n', f_dominant, T_dominant);
fprintf('=======================================\n');


%% =========================================================
%  HELPER FUNCTION: Red-Blue diverging colormap
% ==========================================================
function cmap = redblue_map(n)
% Creates a red-white-blue diverging colormap (n levels)
if nargin < 1; n = 64; end
half = floor(n/2);
r1 = linspace(1,1,half)'; g1 = linspace(0,1,half)'; b1 = linspace(0,1,half)';
r2 = linspace(1,0,n-half)'; g2 = linspace(1,0,n-half)'; b2 = linspace(1,0,n-half)';
cmap = [[r1;r2],[g1;g2],[b1;b2]];
end