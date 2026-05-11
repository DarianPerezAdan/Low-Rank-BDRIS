"""
CDF of user rates: NN low-rank min-rate fairness sweep vs baselines.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import matplotlib.pyplot as plt
import h5py
import torch as th
import torch.nn as nn
import pandas as pd
from datetime import datetime

from OptimizeBDRIS_MIMOMAC_MOItWF import OptimizeBDRIS_MIMOMAC_MOItWF
from SR_MIMOMAC import SR_MIMOMAC
from iterative_waterfill import iterative_waterfill


NUM_REALIZATIONS = 1000
MAT_FILENAME = 'paperWCL_sim.mat'

NN_FULLRANK_PATH = './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2.pt'

NN_LOWRANK_LAMBDAS = {
    0.0: './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2_rank16.pt',
    0.1: './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2_rank16_minratef1.pt',
    0.3: './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2_rank16_minratef3.pt',
    0.5: './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2_rank16_minratef5.pt',
    0.7: './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2_rank16_minratef7.pt',
}

PMAX_DBM = 10
EXPORT_CSV = True
CSV_FILENAME = f'cdfs_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'


def load_channels_from_mat_hdf5(filename, num_realizations=None):
    def extract_complex_structured(h5_dataset, idx):
        data = h5_dataset[idx, :, :]
        return data['real'] + 1j * data['imag']

    with h5py.File(filename, 'r') as f:
        K = int(f['K'][0, 0])
        M = int(f['NaBS'][0, 0])
        N = int(f['NaRIS'][0, 0])
        Ntx = int(f['NaUe'][0, 0])
        total = int(f['N_realizations'][0, 0])
        actual = min(num_realizations, total) if num_realizations else total

        Nrx, M_ris = M, N
        Hd_all, G_all = [], []
        F_all = np.zeros((actual, Nrx, M_ris), dtype=complex)

        for i in range(actual):
            H_K_full = extract_complex_structured(f['H_K'], i)
            Hd_full = extract_complex_structured(f['Hd'], i)
            F_all[i] = extract_complex_structured(f['hBS'], i)

            Hd_r, G_r = [], []
            for k in range(K):
                cs, ce = k * Ntx, (k + 1) * Ntx
                Hd_r.append(Hd_full[:, cs:ce])
                G_r.append(H_K_full[:, cs:ce].T)
            Hd_all.append(Hd_r)
            G_all.append(G_r)

    return Hd_all, F_all, G_all, K, Ntx, Nrx, M_ris, actual


def detect_architecture_type(state_dict):
    return 'new' if any('input_norm' in key for key in state_dict.keys()) else 'old'


def detect_model_rank(state_dict, N):
    for key in state_dict.keys():
        if 'q_head' in key and 'weight' in key:
            shape = state_dict[key].shape
            if len(shape) == 2:
                q_out = shape[0]
                if q_out == N * N:
                    return N
                elif q_out % N == 0 and q_out // N < N:
                    return q_out // N
    return N


def create_model(M, N, K, Ntx, rank, arch_type,
                 hidden_dim=1536, num_blocks=6, dropout=0.15):
    """Build NN_BDRIS with old or new input-norm architecture."""

    class ChannelAttention(nn.Module):
        def __init__(self, dim, reduction=8):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(dim, dim // reduction), nn.GELU(),
                nn.Linear(dim // reduction, dim), nn.Sigmoid())

        def forward(self, x):
            return x * self.fc(x)

    class ResBlock(nn.Module):
        def __init__(self, dim, dropout=0.1, use_attention=False):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * 2)
            self.fc2 = nn.Linear(dim * 2, dim)
            self.norm2 = nn.LayerNorm(dim)
            self.dropout = nn.Dropout(dropout)
            self.use_attention = use_attention
            if use_attention:
                self.attention = ChannelAttention(dim)

        def forward(self, x):
            r = x
            x = nn.functional.gelu(self.fc1(self.norm1(x)))
            x = self.norm2(self.fc2(self.dropout(x)))
            if self.use_attention:
                x = self.attention(x)
            return x + r

    class NN_BDRIS(nn.Module):
        def __init__(self, use_input_norm):
            super().__init__()
            self.M, self.N, self.K, self.Ntx, self.rank = M, N, K, Ntx, rank
            self.use_input_norm = use_input_norm
            input_size = (M * N + K * Ntx * N + K * M * Ntx) * 2

            if use_input_norm:
                self.input_norm = nn.LayerNorm(input_size)
                self.encoder = nn.Sequential(
                    nn.Linear(input_size, hidden_dim), nn.GELU(),
                    nn.LayerNorm(hidden_dim), nn.Dropout(dropout))
            else:
                self.encoder = nn.Sequential(
                    nn.Linear(input_size, hidden_dim), nn.GELU(),
                    nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
                    nn.LayerNorm(hidden_dim))

            self.blocks = nn.ModuleList([
                ResBlock(hidden_dim, dropout, i % 2 == 0)
                for i in range(num_blocks)])

            self.phase_head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, rank))

            self.q_head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, N * rank))

        def forward(self, hBS, G_all, Hd_all):
            B = hBS.shape[0]
            x = th.cat([
                hBS.reshape(B, -1).real, hBS.reshape(B, -1).imag,
                G_all.reshape(B, -1).real, G_all.reshape(B, -1).imag,
                Hd_all.reshape(B, -1).real, Hd_all.reshape(B, -1).imag
            ], dim=1)

            if self.use_input_norm:
                x = self.input_norm(x)
            x = self.encoder(x)
            for b in self.blocks:
                x = b(x)

            phases = th.pi * th.tanh(self.phase_head(x) * 0.1)
            Q, _ = th.linalg.qr(self.q_head(x).reshape(B, self.N, self.rank))
            Lambda = th.diag_embed(th.exp(1j * phases.to(th.cfloat)))
            Qc = Q.to(th.cfloat)
            return Qc @ Lambda @ Qc.transpose(-2, -1)

    return NN_BDRIS(use_input_norm=(arch_type == 'new'))


def load_nn_model(path, M, N, K, Ntx, device, name="Model"):
    if not path or not os.path.exists(path):
        print(f"  {name}: Not found at {path}")
        return None, None, None
    try:
        sd = th.load(path, map_location=device, weights_only=True)
        arch = detect_architecture_type(sd)
        rank = detect_model_rank(sd, N)
        print(f"  {name}: arch={arch}, rank={rank}")

        model = create_model(M, N, K, Ntx, rank, arch).to(device)
        model.load_state_dict(sd)
        model.eval()
        return model, rank, arch
    except Exception as e:
        print(f"  {name}: Load failed - {e}")
        return None, None, None


def nn_predict_theta(model, F, G, Hd, device):
    K, M, N, Ntx = len(Hd), F.shape[0], F.shape[1], G[0].shape[0]
    hBS = th.tensor(F, dtype=th.cfloat, device=device).unsqueeze(0)
    Gt = th.tensor(np.stack([G[k] for k in range(K)]),
                   dtype=th.cfloat, device=device).unsqueeze(0)
    Hdt = th.tensor(np.stack([Hd[k] if Hd[k].shape == (M, Ntx) else Hd[k].T
                              for k in range(K)]),
                    dtype=th.cfloat, device=device).unsqueeze(0)
    with th.no_grad():
        return model(hBS, Gt, Hdt)[0].cpu().numpy()


def SR_MIMOMAC_SIC(Hd, F, G, Theta, Qtx, sigma2n):
    """
    Per-user rates via Successive Interference Cancellation.
    Decoding order is by descending channel strength.
    Sum of returned rates equals MAC sum-rate capacity.
    """
    K = len(Hd)
    Nrx = Hd[0].shape[0]

    Heq = [Hd[k] + F @ Theta @ G[k].conj().T for k in range(K)]

    strengths = [np.real(np.trace(Heq[k] @ Qtx[k] @ Heq[k].conj().T))
                 for k in range(K)]
    order = np.argsort(strengths)[::-1]

    rates = np.zeros(K)
    for idx, k in enumerate(order):
        interference = sigma2n * np.eye(Nrx, dtype=complex)
        for j in order[idx + 1:]:
            interference += Heq[j] @ Qtx[j] @ Heq[j].conj().T

        signal_plus_int = interference + Heq[k] @ Qtx[k] @ Heq[k].conj().T

        sign_si, logdet_si = np.linalg.slogdet(signal_plus_int)
        sign_i, logdet_i = np.linalg.slogdet(interference)

        if sign_si > 0 and sign_i > 0:
            rates[k] = max(0.0, (logdet_si - logdet_i) / np.log(2))

    return np.real(rates)


def compute_user_rates(Hd, F, G, Theta, Qtx, sigma2n):
    return SR_MIMOMAC_SIC(Hd, F, G, Theta, Qtx, sigma2n)


def compute_all_user_rates(Hd, F, G, K, Ntx, Nrx, M_ris, Pmax, sigma2n,
                           nn_full, nn_lr_models, device, Theta_rnd):
    res = {}
    Qiso = [(Pmax / Ntx) * np.eye(Ntx, dtype=complex) for _ in range(K)]
    wfp = {'maxiter': 40, 'threshold': 1e-12}

    _, Qrw = iterative_waterfill(Hd, F, G, Theta_rnd, Pmax, sigma2n, wfp)
    res['random_wf'] = compute_user_rates(Hd, F, G, Theta_rnd, Qrw, sigma2n)

    Qi = np.linalg.qr(np.random.randn(M_ris, M_ris) +
                      1j * np.random.randn(M_ris, M_ris))[0]
    Ti = Qi @ Qi.T
    try:
        _, _, Tm, Qm = OptimizeBDRIS_MIMOMAC_MOItWF(
            Hd, F, G, Ti, Qiso, sigma2n,
            {'maxiter': 30, 'threshold': 1e-3,
             'maxiterMO': 100, 'thresholdMO': 1e-3,
             'maxiterItWF': 40, 'thresholdItWF': 1e-12})
        res['mo_wf'] = compute_user_rates(Hd, F, G, Tm, Qm, sigma2n)
    except Exception:
        res['mo_wf'] = np.zeros(K)

    if nn_full is not None:
        try:
            Tnn = nn_predict_theta(nn_full, F, G, Hd, device)
            _, Qnn = iterative_waterfill(Hd, F, G, Tnn, Pmax, sigma2n, wfp)
            res['nn_fullrank'] = compute_user_rates(Hd, F, G, Tnn, Qnn, sigma2n)
        except Exception:
            res['nn_fullrank'] = np.zeros(K)
    else:
        res['nn_fullrank'] = np.zeros(K)

    for lam, model in nn_lr_models.items():
        key = f'nn_lr_lambda{lam}'
        if model is not None:
            try:
                Tnn = nn_predict_theta(model, F, G, Hd, device)
                _, Qnn = iterative_waterfill(Hd, F, G, Tnn, Pmax, sigma2n, wfp)
                res[key] = compute_user_rates(Hd, F, G, Tnn, Qnn, sigma2n)
            except Exception:
                res[key] = np.zeros(K)
        else:
            res[key] = np.zeros(K)

    return res


if __name__ == "__main__":
    Pmax = 10 ** ((PMAX_DBM - 30) / 10)
    sigma2n = 10 ** ((-174 + 10 * np.log10(20 * 1e6)) / 10)

    print(f"CDF of User Rates (Pmax={PMAX_DBM} dBm)")

    Hd_all, F_all, G_all, K, Ntx, Nrx, M_ris, actual = load_channels_from_mat_hdf5(
        MAT_FILENAME, NUM_REALIZATIONS)
    print(f"System: K={K}, Ntx={Ntx}, Nrx={Nrx}, N={M_ris}, Realizations={actual}")

    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print("\nLoading models...")
    nn_full, fr_rank, fr_arch = load_nn_model(
        NN_FULLRANK_PATH, Nrx, M_ris, K, Ntx, device, "NN full-rank")

    nn_lr_models = {}
    for lam, path in NN_LOWRANK_LAMBDAS.items():
        m, _, _ = load_nn_model(path, Nrx, M_ris, K, Ntx, device,
                                f"NN low-rank lambda={lam}")
        nn_lr_models[lam] = m

    methods = ['nn_fullrank', 'mo_wf', 'random_wf']
    methods += [f'nn_lr_lambda{lam}' for lam in NN_LOWRANK_LAMBDAS.keys()]

    all_rates = {m: [] for m in methods}

    Theta_rnds = []
    for _ in range(actual):
        Q = np.linalg.qr(np.random.randn(M_ris, M_ris) +
                         1j * np.random.randn(M_ris, M_ris))[0]
        Theta_rnds.append(Q @ Q.T)

    print("\nProcessing realizations...")
    for si in range(actual):
        if (si + 1) % 50 == 0:
            print(f"  {si + 1}/{actual}")
        res = compute_all_user_rates(
            Hd_all[si], F_all[si], G_all[si],
            K, Ntx, Nrx, M_ris, Pmax, sigma2n,
            nn_full, nn_lr_models, device, Theta_rnds[si])
        for m in methods:
            if m in res:
                all_rates[m].extend(res[m])

    for m in methods:
        all_rates[m] = np.array(all_rates[m])

    valid_methods = [m for m in methods
                     if len(all_rates[m][all_rates[m] > 0]) > 0]

    if EXPORT_CSV:
        method_data = {}
        max_len = 0
        for m in valid_methods:
            rates = all_rates[m][all_rates[m] > 0]
            if len(rates) > 0:
                sr = np.sort(rates)
                cdf = np.arange(1, len(sr) + 1) / len(sr)
                method_data[m] = (sr, cdf)
                max_len = max(max_len, len(sr))

        csv_rows = []
        for i in range(max_len):
            row = []
            for m in valid_methods:
                if m in method_data:
                    sr, cdf = method_data[m]
                    if i < len(sr):
                        row.extend([sr[i], cdf[i]])
                    else:
                        row.extend(['', ''])
                else:
                    row.extend(['', ''])
            csv_rows.append(row)

        df = pd.DataFrame(csv_rows)
        df.to_csv(CSV_FILENAME, index=False, header=False)
        print(f"\nData exported: {CSV_FILENAME}")

    fig, ax = plt.subplots(figsize=(7, 4.5))

    NavyBlue = '#000080'
    Violet = '#8000FF'

    solid_styles = {
        'nn_fullrank': {'color': NavyBlue, 'linestyle': '-',
                        'linewidth': 2.5, 'label': 'NN + WF'},
        'nn_lr_lambda0.0': {'color': 'black', 'linestyle': '-',
                            'linewidth': 2.5, 'label': 'NN + WF (low-rank)'},
        'mo_wf':      {'color': 'red', 'linestyle': '-',
                       'linewidth': 2.5, 'label': 'MO + WF [5]'},
        'random_wf':  {'color': Violet, 'linestyle': '-',
                       'linewidth': 2.5, 'label': 'Random + WF'},
    }

    lambda_styles = {
        0.1: {'linestyle': (0, (5, 3)),    'label': r'$\lambda{=}0.1$'},
        0.3: {'linestyle': (0, (1, 1)),    'label': r'$\lambda{=}0.3$'},
        0.5: {'linestyle': (0, (5, 2, 1, 2)), 'label': r'$\lambda{=}0.5$'},
        0.7: {'linestyle': (0, (1, 4)),    'label': r'$\lambda{=}0.7$'},
    }

    for m in ['nn_fullrank', 'nn_lr_lambda0.0', 'mo_wf', 'random_wf']:
        if m in valid_methods:
            rates = all_rates[m][all_rates[m] > 0]
            s = solid_styles[m]
            ax.plot(np.sort(rates),
                    np.arange(1, len(rates) + 1) / len(rates),
                    color=s['color'], linestyle=s['linestyle'],
                    linewidth=s['linewidth'], label=s['label'])

    for lam, style in lambda_styles.items():
        key = f'nn_lr_lambda{lam}'
        if key in valid_methods:
            rates = all_rates[key][all_rates[key] > 0]
            ax.plot(np.sort(rates),
                    np.arange(1, len(rates) + 1) / len(rates),
                    color='black', linestyle=style['linestyle'],
                    linewidth=2.0, label=style['label'])

    ax.set_xlabel('User Rate (b/s/Hz)', fontsize=11)
    ax.set_ylabel('CDF', fontsize=11)
    ax.legend(fontsize=8, loc='lower right', ncol=1, frameon=True)
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.set_xlim([0, 13])
    ax.set_ylim([0, 1.0])

    plt.tight_layout()
    plt.savefig('cdf_user_rates.png', dpi=300, bbox_inches='tight')
    print("Figure saved: cdf_user_rates.png")
    plt.show()