%% ME5311 Project 1 - SVD Cumulative Energy (Standalone)
% Run this script in the same folder as vector_64.mat
% Output: ME5311_SVD_energy.png / .pdf

clear; clc; close all;

%% ── 1. LOAD DATA ─────────────────────────────────────────
fprintf('Loading data...\n');
data   = load('vector_64.mat');
vector = data.vector;          % [15000, 64, 64, 2]
[nt, ny, nx, ~] = size(vector);
fprintf('Loaded: [%d x %d x %d x 2]\n', nt, ny, nx);

u = squeeze(vector(:,:,:,1)); % [nt, ny, nx]
v = squeeze(vector(:,:,:,2));

%% ── 2. SUBTRACT TIME MEAN ────────────────────────────────
u_mean  = squeeze(mean(u, 1));           % [ny, nx]
v_mean  = squeeze(mean(v, 1));
u_fluct = u - reshape(u_mean, [1,ny,nx]);
v_fluct = v - reshape(v_mean, [1,ny,nx]);

%% ── 3. BUILD DATA MATRIX [2·nx·ny × nt] ─────────────────
u_mat = reshape(u_fluct, [nt, nx*ny])'; % [nx*ny, nt]
v_mat = reshape(v_fluct, [nt, nx*ny])';
X     = [u_mat; v_mat];                 % [2*nx*ny, nt]
fprintf('Data matrix: [%d x %d]\n', size(X,1), size(X,2));

%% ── 4. ECONOMY SVD ───────────────────────────────────────
fprintf('Computing SVD...\n');
[~, S, ~]      = svd(X, 'econ');
singular_vals  = diag(S);
energy         = singular_vals.^2 / sum(singular_vals.^2);
cum_energy     = cumsum(energy);
fprintf('SVD done. Total modes: %d\n', length(singular_vals));

% Threshold crossings
n90 = find(cum_energy >= 0.90, 1);
n95 = find(cum_energy >= 0.95, 1);
n99 = find(cum_energy >= 0.99, 1);
fprintf('Modes for 90%% energy: %d\n', n90);
fprintf('Modes for 95%% energy: %d\n', n95);
fprintf('Modes for 99%% energy: %d\n', n99);

%% ── 5. PLOT ──────────────────────────────────────────────
n_show = 50;
r_axis = 1:n_show;

fig = figure('Units','centimeters','Position',[3 3 14 11]);

% Main curve: black line + filled circles
plot(r_axis, cum_energy(r_axis), 'k-o', ...
    'MarkerFaceColor', 'k', ...
    'MarkerSize',      6,   ...
    'LineWidth',       1.4);
hold on;

% 90% dashed red threshold line with label
yline(0.90, '--', '90% Energy', ...
    'Color',                    [0.85 0.10 0.10], ...
    'LineWidth',                1.8,              ...
    'FontSize',                 11,               ...
    'FontWeight',               'bold',           ...
    'LabelHorizontalAlignment', 'right',          ...
    'LabelVerticalAlignment',   'bottom');

% Axes
xlim([1  n_show]);
ylim([0.3 1.0]);
yticks(0.3:0.1:1.0);
xlabel('Mode Index r',        'FontSize', 13);
ylabel('Cumulative Energy',   'FontSize', 13);
title('(a) Cumulative Energy of Singular Values', 'FontSize', 13);
set(gca, 'FontSize', 11, 'Box', 'on', ...
         'LineWidth', 1.0,  'TickDir', 'in');
grid on;

%% ── 6. SAVE ──────────────────────────────────────────────
exportgraphics(fig, 'ME5311_SVD_energy.png', 'Resolution', 300);
exportgraphics(fig, 'ME5311_SVD_energy.pdf', 'ContentType', 'vector');
fprintf('Saved: ME5311_SVD_energy.png / .pdf\n');