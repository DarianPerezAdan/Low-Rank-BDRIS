"""
Training for low-rank BD-RIS with optional fairness loss.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import gc
import time
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Subset

from waterfilling_gpu import iterative_waterfill_gpu_batch, compute_sum_rate_gpu


DATASET_REALIZATIONS = 100000


def compute_effective_rank_from_channels(F, G_list, threshold=1e-6):
    """
    Effective rank of the joint subspace [F^H, G_1^T, ..., G_K^T].
    """
    if hasattr(F, 'cpu'):
        F = F.cpu().numpy()
    G_list = [G.cpu().numpy() if hasattr(G, 'cpu') else G for G in G_list]

    Mat_aux = F.conj().T
    for G_k in G_list:
        Mat_aux = np.hstack([Mat_aux, G_k.T])

    _, S, _ = np.linalg.svd(Mat_aux, full_matrices=False)
    rank = np.sum(S > threshold * S[0])
    return int(rank)


def compute_rank_from_batch(hBS_batch, G_batch, num_samples=10):
    """Average effective rank over a batch."""
    batch_size = min(num_samples, hBS_batch.shape[0])
    ranks = []
    for i in range(batch_size):
        F = hBS_batch[i]
        G_list = [G_batch[i, k] for k in range(G_batch.shape[1])]
        ranks.append(compute_effective_rank_from_channels(F, G_list))
    return int(np.round(np.mean(ranks)))


# System dimensions
M = 10
N = 30
K = 5
Ntx = 2

# Theta rank: None / 'full' (full-rank), 'auto' (computed from channels), or int
LOW_RANK_THETA = 'auto'

# Fairness: None, 'proportional', 'minrate', 'jain'
FAIRNESS_TYPE = 'minrate'
FAIRNESS_WEIGHT = 0.9

# Curriculum learning. If False, train with WF loss (num_wf_iter=10) from epoch 0.
USE_CURRICULUM = True

# Training
BATCH_SIZE = 128
NUM_EPOCHS = 150
BASE_LR = 5e-4

# Curriculum schedule: (epoch_start, wf_iterations, alpha_iso)
CURRICULUM_SCHEDULE = [
    (0,  0,  1.0),
    (30, 10, 0.85),
]

# Used when USE_CURRICULUM=False
NO_CURRICULUM_WF_ITER = 30
NO_CURRICULUM_LAMBDA_SMOOTH = 0.0

# Validation
VALIDATE_EVERY = 5
ITWF_VAL_SAMPLES = 500
ITWF_VAL_MAXITER = 30

# Curriculum: full-WF validation and saving every 30 epochs from epoch 30
ITWF_VAL_EPOCHS_CURR = [0, 30, 60, 90, 120, 145]
SAVE_CHECK_EVERY_CURR = 30
SAVE_START_EPOCH_CURR = 30

# Architecture
HIDDEN_DIM = 1536
NUM_BLOCKS = 6
USE_ATTENTION = True
DROPOUT = 0.15

# Optimization
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 1.0
WARMUP_EPOCHS = 5
USE_COSINE_ANNEALING = True

# Augmentation
USE_PHASE_AUGMENTATION = True
PHASE_NOISE_STD = 0.05


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.GELU(),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class ImprovedResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1, use_attention=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.use_attention = use_attention
        if use_attention:
            self.attention = ChannelAttention(dim)

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.norm2(x)
        if self.use_attention:
            x = self.attention(x)
        return x + residual


class ImprovedNN_BDRIS(nn.Module):
    """
    BD-RIS network. Outputs Theta = Q @ Lambda @ Q^T with Q real orthonormal
    of shape (N, rank) and Lambda diagonal of unit-magnitude phases.
    Theta is symmetric and unitary, with rank equal to `rank` (or N if None).
    """
    def __init__(self, M, N, K, Ntx, hidden_dim=1536, num_blocks=6,
                 dropout=0.15, use_attention=True, rank=None,
                 use_custom_init=True):
        super().__init__()
        self.M = M
        self.N = N
        self.K = K
        self.Ntx = Ntx
        self.rank = rank if rank is not None else N

        input_size = (M * N + K * Ntx * N + K * M * Ntx) * 2

        self.input_norm = nn.LayerNorm(input_size)
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        self.blocks = nn.ModuleList([
            ImprovedResidualBlock(hidden_dim, dropout,
                                  use_attention=(use_attention and i % 2 == 0))
            for i in range(num_blocks)
        ])

        self.phase_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.rank),
        )

        self.q_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, N * self.rank),
        )

        self._initialize_weights(use_custom_init=use_custom_init)

    def _initialize_weights(self, use_custom_init=True):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if use_custom_init:
            nn.init.uniform_(self.phase_head[-1].bias, -0.5, 0.5)
            nn.init.normal_(self.q_head[-1].weight, std=0.01)

    def forward(self, hBS, G_all, Hd_all):
        B = hBS.shape[0]

        hBS_flat = hBS.reshape(B, -1)
        G_flat = G_all.reshape(B, -1)
        Hd_flat = Hd_all.reshape(B, -1)

        x = th.cat([
            hBS_flat.real, hBS_flat.imag,
            G_flat.real, G_flat.imag,
            Hd_flat.real, Hd_flat.imag
        ], dim=1)

        x = self.input_norm(x)
        x = self.encoder(x)

        for block in self.blocks:
            x = block(x)

        phases = th.pi * th.tanh(self.phase_head(x) * 0.1)
        q_flat = self.q_head(x)

        Q_real = q_flat.reshape(B, self.N, self.rank)
        Q, _ = th.linalg.qr(Q_real)

        Lambda = th.diag_embed(th.exp(1j * phases.to(th.cfloat)))
        Q_complex = Q.to(th.cfloat)
        Theta = Q_complex @ Lambda @ Q_complex.transpose(-2, -1)

        return Theta


def compute_user_rates_batch(Heq, Qtx, sigma2n):
    """Per-user rates, shape (B, K)."""
    B, K, M, Ntx = Heq.shape
    device = Heq.device
    user_rates = th.zeros(B, K, device=device)

    for k in range(K):
        Hk = Heq[:, k, :, :]
        Qk = Qtx[:, k, :, :]
        signal_k = th.bmm(th.bmm(Hk, Qk), Hk.conj().transpose(-2, -1))

        R_k = sigma2n * th.eye(M, dtype=th.cfloat, device=device).unsqueeze(0).expand(B, -1, -1).clone()
        for j in range(K):
            if j != k:
                Hj = Heq[:, j, :, :]
                Qj = Qtx[:, j, :, :]
                R_k = R_k + th.bmm(th.bmm(Hj, Qj), Hj.conj().transpose(-2, -1))

        R_plus_S = R_k + signal_k
        _, logdet_total = th.linalg.slogdet(R_plus_S)
        _, logdet_noise = th.linalg.slogdet(R_k)
        rate_k = (logdet_total.real - logdet_noise.real) / th.log(th.tensor(2.0, device=device))
        user_rates[:, k] = rate_k.clamp(min=0)

    return user_rates


def compute_fairness_penalty(user_rates, fairness_type='proportional', temperature=0.1):
    """
    Fairness penalty (lower = fairer). Added to the loss as
    loss = -SR + weight * penalty.
    """
    B, K = user_rates.shape
    eps = 1e-8

    if fairness_type == 'proportional':
        log_rates = th.log(user_rates + eps)
        penalty = -log_rates.sum(dim=1).mean()
    elif fairness_type == 'minrate':
        soft_min = -temperature * th.logsumexp(-user_rates / temperature, dim=1)
        penalty = -soft_min.mean()
    elif fairness_type == 'jain':
        sum_rates = user_rates.sum(dim=1)
        sum_sq_rates = (user_rates ** 2).sum(dim=1)
        jain = (sum_rates ** 2) / (K * sum_sq_rates + eps)
        penalty = (1 - jain).mean()
    else:
        penalty = th.tensor(0.0, device=user_rates.device)

    return penalty


def compute_effective_channels(Hd, F, G, Theta):
    B, K, M, Ntx = Hd.shape
    G_H = G.conj().transpose(-2, -1)
    FTheta = th.bmm(F, Theta)

    Heq_list = []
    for k in range(K):
        G_k_H = G_H[:, k, :, :]
        RIS_contrib = th.bmm(FTheta, G_k_H)
        Heq_k = Hd[:, k, :, :] + RIS_contrib
        Heq_list.append(Heq_k)

    return th.stack(Heq_list, dim=1)


def compute_sum_rate_from_heq(Heq, Qtx, sigma2n):
    B, K, M, Ntx = Heq.shape
    device = Heq.device

    Rn = sigma2n * th.eye(M, dtype=th.cfloat, device=device).unsqueeze(0).expand(B, -1, -1).clone()
    for k in range(K):
        Hk = Heq[:, k, :, :]
        Qk = Qtx[:, k, :, :]
        Rn = Rn + th.bmm(th.bmm(Hk, Qk), Hk.conj().transpose(-2, -1))

    _, logdet_Rn = th.linalg.slogdet(Rn)
    log_sigma2n_I = M * th.log(th.tensor(sigma2n, device=device, dtype=th.float32))
    sum_rate = (logdet_Rn.real - log_sigma2n_I) / th.log(th.tensor(2.0, device=device))
    return sum_rate


def differentiable_waterfill_powers(sinrs, Pmax, temperature=10.0):
    eps = 1e-10
    inv_sinrs = 1.0 / (sinrs + eps)
    B, L = sinrs.shape

    mu = (Pmax + inv_sinrs.sum(dim=1, keepdim=True)) / L
    raw_powers = mu - inv_sinrs
    powers = F.softplus(raw_powers * temperature) / temperature

    total_power = powers.sum(dim=1, keepdim=True) + eps
    powers = powers * Pmax / total_power
    return powers


def differentiable_wf_iteration_no_svd(Heq, Qtx, Pmax, sigma2n, user_idx):
    B, K, M, Ntx = Heq.shape
    device = Heq.device
    k = user_idx

    Hk = Heq[:, k, :, :]

    Rn = sigma2n * th.eye(M, dtype=th.cfloat, device=device).unsqueeze(0).expand(B, -1, -1).clone()
    for j in range(K):
        if j != k:
            Hj = Heq[:, j, :, :]
            Qj = Qtx[:, j, :, :]
            Rn = Rn + th.bmm(th.bmm(Hj, Qj), Hj.conj().transpose(-2, -1))

    Rn_inv = th.linalg.inv(Rn + 1e-8 * th.eye(M, dtype=th.cfloat, device=device).unsqueeze(0))
    Hk_H = Hk.conj().transpose(-2, -1)
    HRinvH = th.bmm(th.bmm(Hk_H, Rn_inv), Hk)

    eigvals, eigvecs = th.linalg.eigh(HRinvH)
    eigvals = eigvals.real.clamp(min=1e-10)

    powers = differentiable_waterfill_powers(eigvals, Pmax)

    P_diag = th.diag_embed(powers.to(th.cfloat))
    Qtx_k_new = th.bmm(th.bmm(eigvecs, P_diag), eigvecs.conj().transpose(-2, -1))
    return Qtx_k_new


def compute_loss_with_detached_wf(model, hBS, G_all, Hd_all, Pmax, sigma2n,
                                  num_wf_iter=10, lambda_smooth=0.9,
                                  fairness_type=None, fairness_weight=0.1):
    """Loss with non-differentiable waterfilling (Qtx detached from graph)."""
    B = hBS.shape[0]
    K = G_all.shape[1]
    Ntx = G_all.shape[2]
    device = hBS.device

    Theta = model(hBS, G_all, Hd_all)
    Heq = compute_effective_channels(Hd_all, hBS, G_all, Theta)

    with th.no_grad():
        Qtx = iterative_waterfill_gpu_batch(
            Hd_all, hBS, G_all, Theta.detach(), Pmax, sigma2n,
            max_iter=num_wf_iter, lambda_smooth=lambda_smooth
        )
    Qtx = Qtx.detach()

    sum_rate = compute_sum_rate_from_heq(Heq, Qtx, sigma2n)
    loss = -sum_rate.mean()

    if fairness_type is not None and fairness_weight > 0:
        user_rates = compute_user_rates_batch(Heq, Qtx, sigma2n)
        fairness_penalty = compute_fairness_penalty(user_rates, fairness_type)
        loss = loss + (fairness_weight * 10.0) * fairness_penalty

    return loss, Theta


def compute_loss_with_differentiable_wf(model, hBS, G_all, Hd_all, Pmax, sigma2n,
                                        num_wf_iter=5, smooth=0.7,
                                        fairness_type=None, fairness_weight=0.1):
    """Loss with differentiable waterfilling and optional fairness."""
    B = hBS.shape[0]
    K = G_all.shape[1]
    Ntx = G_all.shape[2]
    device = hBS.device

    Theta = model(hBS, G_all, Hd_all)
    Heq = compute_effective_channels(Hd_all, hBS, G_all, Theta)

    Qtx_list = [(Pmax / Ntx) * th.eye(Ntx, dtype=th.cfloat, device=device).unsqueeze(0).expand(B, -1, -1).clone()
                for _ in range(K)]

    for _ in range(num_wf_iter):
        new_Qtx_list = []
        for k in range(K):
            Qtx_stacked = th.stack(Qtx_list, dim=1)
            Qtx_k_new = differentiable_wf_iteration_no_svd(Heq, Qtx_stacked, Pmax, sigma2n, k)
            Qtx_k_updated = smooth * Qtx_list[k] + (1 - smooth) * Qtx_k_new
            new_Qtx_list.append(Qtx_k_updated)
        Qtx_list = new_Qtx_list

    Qtx = th.stack(Qtx_list, dim=1)
    sum_rate = compute_sum_rate_from_heq(Heq, Qtx, sigma2n)

    loss = -sum_rate.mean()

    if fairness_type is not None and fairness_weight > 0:
        user_rates = compute_user_rates_batch(Heq, Qtx, sigma2n)
        fairness_penalty = compute_fairness_penalty(user_rates, fairness_type)
        loss = loss + (fairness_weight * 10.0) * fairness_penalty

    return loss, Theta


def compute_loss_isotropic(model, hBS, G_all, Hd_all, Pmax, sigma2n,
                           fairness_type=None, fairness_weight=0.1):
    """Loss with isotropic Qtx and optional fairness."""
    B = hBS.shape[0]
    K = G_all.shape[1]
    Ntx = G_all.shape[2]
    device = hBS.device

    Theta = model(hBS, G_all, Hd_all)
    Heq = compute_effective_channels(Hd_all, hBS, G_all, Theta)

    Qtx = (Pmax / Ntx) * th.eye(Ntx, dtype=th.cfloat, device=device)
    Qtx = Qtx.unsqueeze(0).unsqueeze(0).expand(B, K, -1, -1)

    sum_rate = compute_sum_rate_from_heq(Heq, Qtx, sigma2n)

    loss = -sum_rate.mean()

    if fairness_type is not None and fairness_weight > 0:
        user_rates = compute_user_rates_batch(Heq, Qtx, sigma2n)
        fairness_penalty = compute_fairness_penalty(user_rates, fairness_type)
        loss = loss + (fairness_weight * 10.0) * fairness_penalty

    return loss, Theta


def augment_channels(hBS, G_all, Hd_all, phase_noise_std=0.05):
    B = hBS.shape[0]
    device = hBS.device
    phase = th.randn(B, 1, 1, device=device) * phase_noise_std
    rotation = th.exp(1j * phase)
    return hBS * rotation, G_all * rotation.unsqueeze(1), Hd_all * rotation.unsqueeze(1)


def get_curriculum_params(epoch, schedule):
    wf_iter = 0
    alpha = 1.0
    for start_epoch, wf, a in schedule:
        if epoch >= start_epoch:
            wf_iter = wf
            alpha = a
    return wf_iter, alpha


def train_epoch(model, train_loader, optimizer, Pmax, sigma2n, epoch,
                curriculum_schedule, fairness_type, fairness_weight,
                use_curriculum=True, use_augmentation=True, device='cuda'):
    model.train()

    if use_curriculum:
        wf_iter, alpha_iso = get_curriculum_params(epoch, curriculum_schedule)
    else:
        wf_iter, alpha_iso = NO_CURRICULUM_WF_ITER, 0.0

    total_loss = 0.0
    total_sr = 0.0
    num_batches = len(train_loader)
    epoch_start = time.time()

    for batch_idx, batch in enumerate(train_loader):
        hBS, G_all, Hd_all = batch
        hBS = hBS.to(device)
        G_all = G_all.to(device)
        Hd_all = Hd_all.to(device)

        if use_augmentation and USE_PHASE_AUGMENTATION:
            hBS, G_all, Hd_all = augment_channels(hBS, G_all, Hd_all, PHASE_NOISE_STD)

        optimizer.zero_grad()

        if not use_curriculum:
            loss, _ = compute_loss_with_detached_wf(
                model, hBS, G_all, Hd_all, Pmax, sigma2n,
                num_wf_iter=wf_iter,
                lambda_smooth=NO_CURRICULUM_LAMBDA_SMOOTH,
                fairness_type=fairness_type, fairness_weight=fairness_weight
            )
        elif wf_iter == 0:
            loss, _ = compute_loss_isotropic(model, hBS, G_all, Hd_all, Pmax, sigma2n,
                                             fairness_type, fairness_weight)
        else:
            loss_iso, _ = compute_loss_isotropic(model, hBS, G_all, Hd_all, Pmax, sigma2n,
                                                 fairness_type, fairness_weight)
            loss_wf, _ = compute_loss_with_differentiable_wf(
                model, hBS, G_all, Hd_all, Pmax, sigma2n, num_wf_iter=wf_iter,
                fairness_type=fairness_type, fairness_weight=fairness_weight
            )
            loss = alpha_iso * loss_iso + (1 - alpha_iso) * loss_wf

        loss.backward()
        th.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()

        total_loss += loss.item()
        total_sr += -loss.item()

        if (batch_idx + 1) % 50 == 0:
            elapsed = time.time() - epoch_start
            avg_sr = total_sr / (batch_idx + 1)
            print(f'    Batch {batch_idx+1:4d}/{num_batches} | '
                  f'Loss: {loss.item():.4f} | Avg SR: {avg_sr:.2f} b/s/Hz | '
                  f'Time: {elapsed:.1f}s')

    return total_loss / num_batches


def validate_with_full_wf(model, val_loader, Pmax, sigma2n, device='cuda'):
    model.eval()
    total_sum_rate = 0.0
    num_samples = 0

    with th.no_grad():
        for batch in val_loader:
            hBS, G_all, Hd_all = batch
            hBS = hBS.to(device)
            G_all = G_all.to(device)
            Hd_all = Hd_all.to(device)

            B = hBS.shape[0]
            Theta = model(hBS, G_all, Hd_all)

            Qtx = iterative_waterfill_gpu_batch(
                Hd_all, hBS, G_all, Theta, Pmax, sigma2n,
                max_iter=ITWF_VAL_MAXITER
            )

            sum_rate = compute_sum_rate_gpu(Hd_all, hBS, G_all, Theta, Qtx, sigma2n)
            total_sum_rate += sum_rate.sum().item()
            num_samples += B

    return total_sum_rate / num_samples


def main():
    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    if device.type == 'cuda':
        print(f"GPU: {th.cuda.get_device_name(0)}")
        th.backends.cudnn.benchmark = True

    from functionsNN import self_supervised_Dataset

    dataset_path = f'./TrainingDataRepo/Dataset_M_{M}_N_{N}_K_{K}_Ntx_{Ntx}_realiz_{DATASET_REALIZATIONS}_self_supervised.pt'

    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        return

    dataset = self_supervised_Dataset()
    dataset.load(dataset_path)
    print(f"Dataset loaded: {len(dataset)} samples")

    Pmax = dataset.dict_conf['Pmax']
    sigma2n = dataset.dict_conf['sigma2n']
    print(f"Pmax = {Pmax:.6f}, sigma2n = {sigma2n:.2e}")

    if LOW_RANK_THETA == 'auto':
        temp_loader = DataLoader(dataset, batch_size=20, shuffle=False)
        sample_batch = next(iter(temp_loader))
        hBS_sample, G_sample, Hd_sample = sample_batch
        computed_rank = compute_rank_from_batch(hBS_sample, G_sample, num_samples=20)
        effective_rank = min(computed_rank, N)
        print(f"Effective rank (auto): {effective_rank}")
    elif LOW_RANK_THETA is None or LOW_RANK_THETA == 'full':
        effective_rank = None
        print(f"Full-rank Theta (rank = N = {N})")
    elif isinstance(LOW_RANK_THETA, int):
        effective_rank = min(LOW_RANK_THETA, N)
        print(f"Fixed rank: {effective_rank}")
    else:
        raise ValueError(f"Invalid LOW_RANK_THETA value: {LOW_RANK_THETA}")

    print(f"Curriculum: {USE_CURRICULUM}")
    print(f"Fairness: {FAIRNESS_TYPE} (weight={FAIRNESS_WEIGHT})")

    model = ImprovedNN_BDRIS(
        M=M, N=N, K=K, Ntx=Ntx,
        hidden_dim=HIDDEN_DIM,
        num_blocks=NUM_BLOCKS,
        dropout=DROPOUT,
        use_attention=USE_ATTENTION,
        rank=effective_rank,
        use_custom_init=USE_CURRICULUM
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    optimizer = th.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    if USE_COSINE_ANNEALING:
        scheduler = th.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
        )
    else:
        scheduler = th.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    best_sum_rate = 0.0
    start_time = time.time()

    rank_str = f"_rank{effective_rank}" if effective_rank else ""
    if FAIRNESS_TYPE:
        fair_str = f"_{FAIRNESS_TYPE}f{int(round(FAIRNESS_WEIGHT * 10))}"
    else:
        fair_str = ""
    curr_str = "" if USE_CURRICULUM else "_NC"
    model_name = f'Model_M_{M}_N_{N}_K_{K}_Ntx_{Ntx}{rank_str}{fair_str}.pt'

    print(f"Saving as: {model_name}")

    for epoch in range(NUM_EPOCHS):
        epoch_start = time.time()

        if USE_CURRICULUM:
            wf_iter, alpha = get_curriculum_params(epoch, CURRICULUM_SCHEDULE)
        else:
            wf_iter, alpha = NO_CURRICULUM_WF_ITER, 0.0

        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS} | WF_iter={wf_iter}, alpha={alpha:.2f} | "
              f"LR={optimizer.param_groups[0]['lr']:.6f}")

        if epoch < WARMUP_EPOCHS:
            warmup_lr = BASE_LR * (epoch + 1) / WARMUP_EPOCHS
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr

        train_loss = train_epoch(model, train_loader, optimizer, Pmax, sigma2n,
                                 epoch, CURRICULUM_SCHEDULE,
                                 FAIRNESS_TYPE, FAIRNESS_WEIGHT,
                                 use_curriculum=USE_CURRICULUM,
                                 device=device)

        scheduler.step()
        print(f"  Train Loss: {train_loss:.4f}")

        if USE_CURRICULUM:
            itwf_epochs = ITWF_VAL_EPOCHS_CURR
            save_every = SAVE_CHECK_EVERY_CURR
            save_start = SAVE_START_EPOCH_CURR
        else:
            itwf_epochs = ITWF_VAL_EPOCHS_NC
            save_every = SAVE_CHECK_EVERY_NC
            save_start = SAVE_START_EPOCH_NC

        if (epoch + 1) % VALIDATE_EVERY == 0 or (epoch + 1) in itwf_epochs:
            use_full_wf = (epoch + 1) in itwf_epochs or \
                          (epoch >= save_start and (epoch + 1) % save_every == 0)

            if use_full_wf:
                val_subset = Subset(val_dataset, range(min(ITWF_VAL_SAMPLES, len(val_dataset))))
                val_loader_subset = DataLoader(val_subset, batch_size=32, shuffle=False)
                sum_rate = validate_with_full_wf(model, val_loader_subset, Pmax, sigma2n, device)
                print(f"  Val Sum-Rate (full WF): {sum_rate:.2f} b/s/Hz")

                if sum_rate > best_sum_rate:
                    best_sum_rate = sum_rate
                    save_path = f'./TrainingDataRepo/{model_name}'
                    th.save(model.state_dict(), save_path)
                    print(f"  New best, saved to {save_path}")
            else:
                model.eval()
                with th.no_grad():
                    val_loss_sum = 0.0
                    for batch in val_loader:
                        hBS, G_all, Hd_all = batch
                        hBS = hBS.to(device)
                        G_all = G_all.to(device)
                        Hd_all = Hd_all.to(device)
                        loss, _ = compute_loss_isotropic(model, hBS, G_all, Hd_all, Pmax, sigma2n)
                        val_loss_sum += loss.item()
                sum_rate = -val_loss_sum / len(val_loader)
                print(f"  Val Sum-Rate (ISO): {sum_rate:.2f} b/s/Hz")

        epoch_time = time.time() - epoch_start
        print(f"  Epoch time: {epoch_time:.1f}s")

        th.cuda.empty_cache()
        gc.collect()

    total_time = time.time() - start_time
    print(f"\nDone in {total_time/3600:.1f} h. Best sum-rate: {best_sum_rate:.2f} b/s/Hz")
    print(f"Saved as: {model_name}")


if __name__ == '__main__':
    main()