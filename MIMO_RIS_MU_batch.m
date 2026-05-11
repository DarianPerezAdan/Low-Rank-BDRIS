% RIS-aided MU-MIMO channel generator (QuaDRiGa, 3GPP 38.901 UMa).
% Generates Hd, hBS and H_K for the BD-RIS evaluation setup.

clear all; close all; clc;

quadriga_path = '';   % Set to your QuaDRiGa installation directory
if isempty(quadriga_path) || ~exist(quadriga_path, 'dir')
    error('Set quadriga_path to your QuaDRiGa installation directory.');
end
addpath(genpath(quadriga_path));

% Parallel workers
cluster = parcluster('local');
if cluster.NumWorkers < 16
    cluster.NumWorkers = 16;
    saveProfile(cluster);
    delete(gcp('nocreate'));
end

% System parameters
K       = 5;          % users
NaBS    = 10;         % BS antennas
NaUe    = 2;          % UE antennas
NaRIS   = 30;         % RIS elements
dist_loss = 18;

% RIS placement
ris_distance = 50;
ris_angle    = 45;
ris_height   = 20;
ris_gain_db  = 3;

N_realizations = 1000;

% Blocking model
enable_blocked_users        = true;
blocking_distance_threshold = 80;
blocking_prob_nlos_far      = 0.8;
blocking_prob_nlos_near     = 0.4;
blocking_prob_los_far       = 0.2;
blocking_prob_los_near      = 0.0;

% Low-rank BS->RIS channel
enable_lowrank_hBS = true;
hBS_target_rank    = 5;
los_power_ratio    = 0.35;
scatter_rank       = 5;

% Channel power calibration (mean Frobenius norm targets)
mean_pathgain_bs_ris_db   = -43.84;
mean_pathgain_ris_user_db = -44.46;
mean_pathgain_direct_db   = -80.48;

target_power_bs_ris   = sqrt(NaRIS * NaBS) * 10^(mean_pathgain_bs_ris_db/20);
target_power_ris_user = sqrt(NaUe * NaRIS) * 10^(mean_pathgain_ris_user_db/20);
target_power_direct   = sqrt(NaUe * NaBS) * 10^(mean_pathgain_direct_db/20);
ris_gain_linear       = 10^(ris_gain_db/20);

% Batch configuration
batch_size  = 62;
num_batches = ceil(N_realizations / batch_size);

if isempty(gcp('nocreate'))
    cluster     = parcluster('local');
    num_workers = min(feature('numcores'), cluster.NumWorkers);
    parpool('local', num_workers);
end

% Geometry pre-computation
ris_x = ris_distance * cosd(ris_angle);
ris_y = ris_distance * sind(ris_angle);
ris_position = [ris_x; ris_y; ris_height];

limite        = NaBS / 2;
ant_index     = -(limite - 1):limite;
ris_limit     = NaRIS / 2;
ris_ant_index = -(ris_limit - 1):ris_limit;

radius = 100;
angles = linspace(0, 2*pi, K+1);
angles = angles(1:K);

bs_ant_pos  = ant_index * 0.5;
ris_ant_pos = ris_ant_index * 0.25;

% Asymmetric UE array (avoids Toeplitz structure in H_K)
if NaUe == 1
    ue_ant_pos_x = 0; ue_ant_pos_y = 0; ue_ant_pos_z = 0;
else
    switch NaUe
        case 4
            ue_ant_pos_x = [0, 0.5, 1.0, 1.5];
            ue_ant_pos_y = [0, 0,   0,   0.5];
            ue_ant_pos_z = [0, 0,   0,   0];
        case 2
            ue_ant_pos_x = [0, 0.5];
            ue_ant_pos_y = [0, 0.1];
            ue_ant_pos_z = [0, 0];
        case 3
            ue_ant_pos_x = [0, 0.5, 0.25];
            ue_ant_pos_y = [0, 0,   0.43];
            ue_ant_pos_z = [0, 0,   0];
        otherwise
            angles_ue   = (0:NaUe-1) * (2*pi/NaUe) + 0.3;
            radii_ue    = 0.5 * (1 + (0:NaUe-1) / NaUe);
            ue_ant_pos_x = radii_ue .* cos(angles_ue);
            ue_ant_pos_y = radii_ue .* sin(angles_ue);
            ue_ant_pos_z = zeros(1, NaUe);
    end
    ue_ant_pos_x = ue_ant_pos_x - mean(ue_ant_pos_x);
    ue_ant_pos_y = ue_ant_pos_y - mean(ue_ant_pos_y);
end

start_time    = tic;
batch_results = cell(num_batches, 1);

parfor batch_idx = 1:num_batches

    if batch_idx == num_batches
        current_batch_size = N_realizations - (batch_idx - 1) * batch_size;
    else
        current_batch_size = batch_size;
    end

    Hd_batch  = zeros(K*NaUe, NaBS,  current_batch_size);
    hBS_batch = zeros(NaRIS,  NaBS,  current_batch_size);
    H_K_batch = zeros(K*NaUe, NaRIS, current_batch_size);
    user_los_batch      = false(K, current_batch_size);
    ris_user_los_batch  = false(K, current_batch_size);
    blocked_users_batch = false(K, current_batch_size);
    hBS_rank_batch      = zeros(current_batch_size, 1);

    s = qd_simulation_parameters;
    s.center_frequency    = 2.6e9;
    s.sample_density      = 8;
    s.use_absolute_delays = 1;
    s.show_progress_bars  = false;

    bs_array = qd_arrayant('omni');
    bs_array.copy_element(1, NaBS);
    bs_array.element_position(1, :) = bs_ant_pos;

    ris_array = qd_arrayant('omni');
    ris_array.copy_element(1, NaRIS);
    for i = 1:NaRIS
        ris_array.Fa(:,:,i) = ris_array.Fa(:,:,i) * ris_gain_linear;
        ris_array.Fb(:,:,i) = ris_array.Fb(:,:,i) * ris_gain_linear;
    end
    ris_array.element_position(1, :) = ris_ant_pos;

    user_radii         = radius * (0.3 + 0.6 * rand(K, current_batch_size));
    user_theta_offsets = (rand(K, current_batch_size) - 0.5) * 2.0;
    los_random         = rand(K, current_batch_size);
    ris_los_random     = rand(K, current_batch_size);
    blocking_random    = rand(K, current_batch_size);

    for real_idx = 1:current_batch_size

        % User positions
        user_positions = zeros(3, K);
        user_distances = zeros(K, 1);
        for k = 1:K
            r     = user_radii(k, real_idx);
            theta = angles(k) + user_theta_offsets(k, real_idx);
            user_positions(1, k) = r * cos(theta);
            user_positions(2, k) = r * sin(theta);
            user_positions(3, k) = 1.5 + randn * 0.1;
            user_distances(k)    = sqrt(user_positions(1,k)^2 + user_positions(2,k)^2);
        end

        % BS->User LOS probability (3GPP UMa)
        P_LOS = ones(K, 1);
        far_mask = user_distances > dist_loss;
        P_LOS(far_mask) = (18 ./ user_distances(far_mask) + ...
                           exp(-user_distances(far_mask)/63) .* ...
                           (1 - 18 ./ user_distances(far_mask)));
        user_los = los_random(:, real_idx) < P_LOS;
        user_los_batch(:, real_idx) = user_los;

        % BS -> Users (direct channels)
        l1 = qd_layout(s);
        l1.set_scenario('3GPP_38.901_UMa_LOS');
        l1.no_tx       = 1;
        l1.tx_position = [0; 0; 25];
        l1.tx_array    = bs_array.copy;
        l1.no_rx       = K;
        l1.rx_position = user_positions;

        for k = 1:K
            ue_array_k = qd_arrayant('omni');
            ue_array_k.copy_element(1, NaUe);
            if NaUe > 1
                unique_pert_x = ue_ant_pos_x + randn(1, NaUe) * 0.1;
                unique_pert_y = ue_ant_pos_y + randn(1, NaUe) * 0.1;
                ue_array_k.element_position(1, :) = unique_pert_x;
                ue_array_k.element_position(2, :) = unique_pert_y;
                ue_array_k.element_position(3, :) = ue_ant_pos_z;
            end
            l1.rx_array(1, k) = ue_array_k;

            track = qd_track('linear', 0, 0);
            track.name = sprintf('U%d', k);
            if user_los(k)
                track.scenario = '3GPP_38.901_UMa_LOS';
            else
                track.scenario = '3GPP_38.901_UMa_NLOS';
            end
            track.initial_position = user_positions(:, k);
            l1.rx_track(1, k) = track;
        end

        c_direct = l1.get_channels;
        for k = 1:K
            H_direct_k = c_direct(k).coeff(:, :, 1);
            if norm(H_direct_k, 'fro') == 0
                H_direct_k = (randn(NaUe, NaBS) + 1i*randn(NaUe, NaBS)) / sqrt(2*NaUe*NaBS);
            end
            Hd_batch((k-1)*NaUe+1:k*NaUe, :, real_idx) = H_direct_k;
        end

        % Blocking
        if enable_blocked_users
            is_far  = user_distances > blocking_distance_threshold;
            is_nlos = ~user_los;
            block_prob = zeros(K, 1);
            block_prob(is_nlos &  is_far)  = blocking_prob_nlos_far;
            block_prob(is_nlos & ~is_far)  = blocking_prob_nlos_near;
            block_prob(~is_nlos &  is_far) = blocking_prob_los_far;
            block_prob(~is_nlos & ~is_far) = blocking_prob_los_near;
            blocked_users = blocking_random(:, real_idx) < block_prob;

            for k = 1:K
                if blocked_users(k)
                    Hd_batch((k-1)*NaUe+1:k*NaUe, :, real_idx) = 0;
                end
            end
            blocked_users_batch(:, real_idx) = blocked_users;
        else
            blocked_users_batch(:, real_idx) = false;
        end

        % BS -> RIS
        l2 = qd_layout(s);
        l2.no_tx       = 1;
        l2.tx_position = [0; 0; 25];
        l2.tx_array    = bs_array.copy;
        l2.no_rx       = 1;
        l2.rx_position = ris_position;
        l2.rx_array    = ris_array.copy;
        l2.set_scenario('3GPP_38.901_UMa_LOS');

        track_ris = qd_track('linear', 0, 0);
        track_ris.name             = 'RIS';
        track_ris.scenario         = '3GPP_38.901_UMa_LOS';
        track_ris.initial_position = ris_position;
        l2.rx_track = track_ris;

        c_bs_ris = l2.get_channels;
        H_bs_ris = c_bs_ris.coeff(:, :, 1).';

        % Low-rank decomposition: dominant LOS + weighted scatter
        if enable_lowrank_hBS
            [U, S, V] = svd(H_bs_ris, 'econ');
            H_los = S(1,1) * U(:,1) * V(:,1)';
            H_scatter = zeros(size(H_bs_ris));
            for rank_idx = 2:min(scatter_rank+1, min(size(S)))
                w = exp(-0.5*(rank_idx-2));
                H_scatter = H_scatter + w * S(rank_idx,rank_idx) * U(:,rank_idx) * V(:,rank_idx)';
            end
            if norm(H_scatter, 'fro') > 0
                H_scatter = H_scatter / norm(H_scatter, 'fro');
            end
            total_power = norm(H_bs_ris, 'fro');
            H_bs_ris = sqrt(los_power_ratio)     * H_los / norm(H_los, 'fro') * total_power + ...
                       sqrt(1 - los_power_ratio) * H_scatter * total_power;
            hBS_rank_batch(real_idx) = min(scatter_rank + 1, min(NaRIS, NaBS));
        else
            hBS_rank_batch(real_idx) = min(NaRIS, NaBS);
        end

        hBS_batch(:, :, real_idx) = H_bs_ris.';

        % RIS -> Users
        l3 = qd_layout(s);
        l3.set_scenario('3GPP_38.901_UMa_LOS');
        l3.no_tx       = 1;
        l3.tx_position = ris_position;
        l3.tx_array    = ris_array.copy;
        l3.no_rx       = K;
        l3.rx_position = user_positions;

        ris_user_distances = sqrt(sum((user_positions - ris_position).^2, 1))';
        P_LOS_ris = ones(K, 1);
        far_mask_ris = ris_user_distances > dist_loss;
        P_LOS_ris(far_mask_ris) = (18 ./ ris_user_distances(far_mask_ris) + ...
                                    exp(-ris_user_distances(far_mask_ris)/63) .* ...
                                    (1 - 18 ./ ris_user_distances(far_mask_ris)));
        ris_user_los = ris_los_random(:, real_idx) < P_LOS_ris;
        ris_user_los_batch(:, real_idx) = ris_user_los;

        for k = 1:K
            ue_array_k = qd_arrayant('omni');
            ue_array_k.copy_element(1, NaUe);
            if NaUe > 1
                unique_pert_x = ue_ant_pos_x + randn(1, NaUe) * 0.1;
                unique_pert_y = ue_ant_pos_y + randn(1, NaUe) * 0.1;
                ue_array_k.element_position(1, :) = unique_pert_x;
                ue_array_k.element_position(2, :) = unique_pert_y;
                ue_array_k.element_position(3, :) = ue_ant_pos_z;
            end
            l3.rx_array(1, k) = ue_array_k;

            track = qd_track('linear', 0, 0);
            track.name = sprintf('RU%d', k);
            if ris_user_los(k)
                track.scenario = '3GPP_38.901_UMa_LOS';
            else
                track.scenario = '3GPP_38.901_UMa_NLOS';
            end
            track.initial_position = user_positions(:, k);
            l3.rx_track(1, k) = track;
        end

        c_ris_user = l3.get_channels;
        for k = 1:K
            H_ris_user    = c_ris_user(k).coeff(:, :, 1);
            current_power = norm(H_ris_user, 'fro');
            if current_power > 0
                H_ris_user = H_ris_user * (target_power_ris_user / current_power);
            else
                H_ris_user = (randn(NaUe, NaRIS) + 1i*randn(NaUe, NaRIS)) / sqrt(2*NaUe*NaRIS) * target_power_ris_user;
            end
            H_K_batch((k-1)*NaUe+1:k*NaUe, :, real_idx) = H_ris_user;
        end
    end

    batch_results{batch_idx}.Hd            = Hd_batch;
    batch_results{batch_idx}.hBS           = hBS_batch;
    batch_results{batch_idx}.H_K           = H_K_batch;
    batch_results{batch_idx}.user_los      = user_los_batch;
    batch_results{batch_idx}.ris_user_los  = ris_user_los_batch;
    batch_results{batch_idx}.blocked_users = blocked_users_batch;
    batch_results{batch_idx}.hBS_rank      = hBS_rank_batch;
end

total_time = toc(start_time);
fprintf('Generation: %d realizations in %.1f s (%.1f real/s)\n', ...
        N_realizations, total_time, N_realizations/total_time);

% Combine batches
Hd  = zeros(K*NaUe, NaBS,  N_realizations);
hBS = zeros(NaRIS,  NaBS,  N_realizations);
H_K = zeros(K*NaUe, NaRIS, N_realizations);
user_los_all      = false(K, N_realizations);
ris_user_los_all  = false(K, N_realizations);
blocked_users_all = false(K, N_realizations);
hBS_rank_all      = zeros(N_realizations, 1);

for batch_idx = 1:num_batches
    start_idx = (batch_idx - 1) * batch_size + 1;
    end_idx   = min(batch_idx * batch_size, N_realizations);
    Hd(:, :, start_idx:end_idx)  = batch_results{batch_idx}.Hd;
    hBS(:, :, start_idx:end_idx) = batch_results{batch_idx}.hBS;
    H_K(:, :, start_idx:end_idx) = batch_results{batch_idx}.H_K;
    user_los_all(:, start_idx:end_idx)      = batch_results{batch_idx}.user_los;
    ris_user_los_all(:, start_idx:end_idx)  = batch_results{batch_idx}.ris_user_los;
    blocked_users_all(:, start_idx:end_idx) = batch_results{batch_idx}.blocked_users;
    hBS_rank_all(start_idx:end_idx)         = batch_results{batch_idx}.hBS_rank;
end
clear batch_results;

% Global power calibration: scales mean Frobenius norm to target.
% Per-realization variability (path loss, LOS/NLOS, blocking) is preserved.
norms_hBS = zeros(N_realizations, 1);
norms_Hd  = zeros(N_realizations, 1);
for i = 1:N_realizations
    norms_hBS(i) = norm(squeeze(hBS(:, :, i)), 'fro');
    norms_Hd(i)  = norm(squeeze(Hd(:, :, i)),  'fro');
end
mean_norm_hBS    = mean(norms_hBS);
non_blocked_mask = norms_Hd > 0;
mean_norm_Hd     = mean(norms_Hd(non_blocked_mask));

scale_hBS = target_power_bs_ris / mean_norm_hBS;
scale_Hd  = target_power_direct / mean_norm_Hd;

hBS = hBS * scale_hBS;
Hd  = Hd  * scale_Hd;

% Save
save('PaperWCL_sim.mat', 'Hd', 'hBS', 'H_K', 'K', 'NaBS', 'NaUe', 'NaRIS', ...
     'N_realizations', 'user_los_all', 'ris_user_los_all', ...
     'blocked_users_all', 'ris_position', 'hBS_rank_all', '-v7.3');

metadata.K               = K;
metadata.NaBS            = NaBS;
metadata.NaUe            = NaUe;
metadata.NaRIS           = NaRIS;
metadata.N_realizations  = N_realizations;
metadata.hBS_target_rank = hBS_target_rank;
metadata.los_power_ratio = los_power_ratio;
metadata.scatter_rank    = scatter_rank;
metadata.ris_position    = ris_position;
metadata.scale_hBS       = scale_hBS;
metadata.scale_H_K       = target_power_ris_user;
metadata.scale_Hd        = scale_Hd;
metadata.blocking_enabled = enable_blocked_users;
save('channel_metadata.mat', 'metadata');

fprintf('Saved PaperWCL_sim.mat (%d realizations)\n', N_realizations);
