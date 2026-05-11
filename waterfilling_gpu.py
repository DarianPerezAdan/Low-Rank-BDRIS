import torch as th
import torch.nn as nn


def waterfilling_gpu(inverse_gains, total_power):
    """
    GPU-accelerated water-filling power allocation.

    Parameters
    ----------
    inverse_gains : torch.Tensor of shape (N,) or (batch, N)
    total_power : float or torch.Tensor

    Returns
    -------
    power_allocation : torch.Tensor
    water_level : torch.Tensor
    """
    device = inverse_gains.device

    if inverse_gains.dim() == 1:
        inverse_gains = inverse_gains.unsqueeze(0)
        batch_mode = False
    else:
        batch_mode = True

    batch_size, N = inverse_gains.shape

    if isinstance(total_power, (int, float)):
        total_power = th.tensor(total_power, device=device, dtype=inverse_gains.dtype)

    sorted_inv_gains, sorted_indices = th.sort(inverse_gains, dim=1)

    power_allocation = th.zeros_like(inverse_gains)
    water_level = th.zeros(batch_size, device=device, dtype=inverse_gains.dtype)

    for k in range(1, N + 1):
        sum_inv = th.sum(sorted_inv_gains[:, :k], dim=1)
        mu_candidate = (total_power + sum_inv) / k

        if k < N:
            valid = mu_candidate < sorted_inv_gains[:, k]
        else:
            valid = th.ones(batch_size, dtype=th.bool, device=device)

        water_level = th.where(valid & (water_level == 0), mu_candidate, water_level)

    for i in range(batch_size):
        mu = water_level[i]
        power_sorted = th.clamp(mu - sorted_inv_gains[i], min=0)
        power_allocation[i, sorted_indices[i]] = power_sorted

    if not batch_mode:
        power_allocation = power_allocation.squeeze(0)
        water_level = water_level.squeeze(0)

    return power_allocation, water_level


def iterative_waterfill_gpu_batch(Hd_batch, F_batch, G_batch, Theta_batch,
                                  Pmax, sigma2n, max_iter=40, lambda_smooth=0.9):
    """
    GPU-accelerated batch iterative waterfilling.

    Parameters
    ----------
    Hd_batch : (batch, K, Nrx, Ntx)
    F_batch : (batch, Nrx, N)
    G_batch : (batch, K, Ntx, N)
    Theta_batch : (batch, N, N)
    Pmax : float
    sigma2n : float
    max_iter : int
    lambda_smooth : float in [0, 1]
        Smoothing factor: Q_new_eff = lambda * Q_old + (1 - lambda) * Q_new.
        Lower values give faster convergence; 0 means no smoothing.

    Returns
    -------
    Qtx_batch : (batch, K, Ntx, Ntx)
    """
    device = Hd_batch.device
    batch_size, K, Nrx, Ntx = Hd_batch.shape
    N = F_batch.shape[2]

    Qtx_batch = (Pmax / Ntx) * th.eye(Ntx, dtype=th.complex64, device=device)
    Qtx_batch = Qtx_batch.unsqueeze(0).unsqueeze(0).repeat(batch_size, K, 1, 1)

    with th.no_grad():
        for iter_idx in range(max_iter):
            Qtx_new_batch = []

            for k in range(K):
                G_k_conj_T = G_batch[:, k].conj().transpose(1, 2)
                Theta_G = th.bmm(Theta_batch, G_k_conj_T)
                F_Theta_G = th.bmm(F_batch, Theta_G)
                Heq_k = Hd_batch[:, k] + F_Theta_G

                sum_int = sigma2n * th.eye(Nrx, dtype=th.complex64, device=device).unsqueeze(0).repeat(batch_size, 1, 1)

                for j in range(K):
                    if j != k:
                        G_j_conj_T = G_batch[:, j].conj().transpose(1, 2)
                        Theta_G_j = th.bmm(Theta_batch, G_j_conj_T)
                        F_Theta_G_j = th.bmm(F_batch, Theta_G_j)
                        Heq_j = Hd_batch[:, j] + F_Theta_G_j

                        term1 = th.bmm(Heq_j, Qtx_batch[:, j])
                        term2 = th.bmm(term1, Heq_j.conj().transpose(1, 2))
                        sum_int = sum_int + term2

                try:
                    L = th.linalg.cholesky(sum_int)
                    L_inv = th.linalg.inv(L)
                    sum_int_inv_sqrt = th.bmm(L_inv.conj().transpose(1, 2), L_inv)
                except Exception:
                    eigvals, eigvecs = th.linalg.eigh(sum_int)
                    eigvals_sqrt_inv = 1.0 / th.sqrt(eigvals.clamp(min=1e-10))
                    sum_int_inv_sqrt = th.bmm(
                        th.bmm(eigvecs, th.diag_embed(eigvals_sqrt_inv)),
                        eigvecs.conj().transpose(1, 2)
                    )

                H_eff = th.bmm(sum_int_inv_sqrt, Heq_k)

                U, S, Vh = th.linalg.svd(H_eff, full_matrices=False)
                V = Vh.conj().transpose(1, 2)

                sinrs = S ** 2
                inverse_gains = 1.0 / sinrs.clamp(min=1e-10)

                p, _ = waterfilling_gpu(inverse_gains, Pmax)

                p_threshold = 1e-6
                p = th.where(p > p_threshold, p, th.zeros_like(p))

                V_p = V * p.unsqueeze(1)
                Qtx_new = th.bmm(V_p, V.conj().transpose(1, 2))

                Qtx_new_batch.append(Qtx_new)

            Qtx_new_all = th.stack(Qtx_new_batch, dim=1)
            Qtx_batch = lambda_smooth * Qtx_batch + (1 - lambda_smooth) * Qtx_new_all

    return Qtx_batch.detach()


def compute_sum_rate_gpu(Hd_batch, F_batch, G_batch, Theta_batch, Qtx_batch, sigma2n):
    """
    Sum rate on GPU for given Theta and Qtx.

    Parameters
    ----------
    Hd_batch : (batch, K, Nrx, Ntx)
    F_batch : (batch, Nrx, N)
    G_batch : (batch, K, Ntx, N)
    Theta_batch : (batch, N, N)
    Qtx_batch : (batch, K, Ntx, Ntx)
    sigma2n : float

    Returns
    -------
    sum_rate : (batch,)
    """
    device = Hd_batch.device
    batch_size, K, Nrx, Ntx = Hd_batch.shape

    sum_rate = th.zeros(batch_size, device=device, dtype=th.float32)

    for k in range(K):
        G_k_conj_T = G_batch[:, k].conj().transpose(1, 2)
        Theta_G = th.bmm(Theta_batch, G_k_conj_T)
        F_Theta_G = th.bmm(F_batch, Theta_G)
        Heq_k = Hd_batch[:, k] + F_Theta_G

        HQ = th.bmm(Heq_k, Qtx_batch[:, k])
        HQH = th.bmm(HQ, Heq_k.conj().transpose(1, 2))

        sum_int = sigma2n * th.eye(Nrx, dtype=th.complex64, device=device).unsqueeze(0).repeat(batch_size, 1, 1)

        for j in range(K):
            if j != k:
                G_j_conj_T = G_batch[:, j].conj().transpose(1, 2)
                Theta_G_j = th.bmm(Theta_batch, G_j_conj_T)
                F_Theta_G_j = th.bmm(F_batch, Theta_G_j)
                Heq_j = Hd_batch[:, j] + F_Theta_G_j

                HQ_j = th.bmm(Heq_j, Qtx_batch[:, j])
                HQH_j = th.bmm(HQ_j, Heq_j.conj().transpose(1, 2))
                sum_int = sum_int + HQH_j

        sum_int_inv = th.linalg.inv(sum_int)
        product = th.bmm(sum_int_inv, HQH)

        eigvals = th.linalg.eigvalsh(product)
        eigvals = eigvals.real.clamp(min=0)

        rate_k = th.sum(th.log2(1 + eigvals), dim=1)
        sum_rate += rate_k

    return sum_rate
