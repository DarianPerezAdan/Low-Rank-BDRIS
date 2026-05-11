"""
Sum Rate vs Pmax validation.
"""

import os
import glob

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import matplotlib.pyplot as plt
import h5py
import torch as th
import pandas as pd
from datetime import datetime

from OptimizeBDRIS_MIMOMAC_MOItWF import OptimizeBDRIS_MIMOMAC_MOItWF
from OptimizeBDRIS_MIMOMAC_MO import OptimizeBDRIS_MIMOMAC_MO as OptimizeBDRIS_MIMOMAC
from SR_MIMOMAC import SR_MIMOMAC
from iterative_waterfill import iterative_waterfill


NUM_REALIZATIONS = 1000
MAT_FILENAME = 'paperWCL_sim.mat'

NN_FULLRANK_PATH = './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2.pt'
NN_LOWRANK_PATH = None
NN_NOCURR_PATH = './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2_NC.pt'

PMAX_DBM_VALUES = np.arange(5, 35, 5)
EXPORT_CSV = True
CSV_FILENAME = f'sum_rate_vs_pmax_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'

CD_MAXITER = 3
CD_NUM_PHASES = 6
CD_TOLERANCE = 1e-3


def optimize_diagonal_ris_coordinate_descent(Hd, F, G, Pmax, sigma2n,
                                             maxiter=3, num_phases=6,
                                             tolerance=1e-3):
    N = F.shape[1]
    K = len(Hd)
    Ntx = G[0].shape[0]

    phi = np.random.uniform(0, 2 * np.pi, N)
    wfp = {'maxiter': 50, 'threshold': 1e-12}
    phase_candidates = np.linspace(0, 2 * np.pi, num_phases, endpoint=False)

    best_sr = -np.inf
    best_phi = phi.copy()
    sr_history = []

    for iteration in range(maxiter):
        Theta = np.diag(np.exp(1j * phi))
        try:
            _, Q = iterative_waterfill(Hd, F, G, Theta, Pmax, sigma2n, wfp)
        except Exception:
            Q = [(Pmax / Ntx) * np.eye(Ntx, dtype=complex) for _ in range(K)]

        for n in range(N):
            best_local_sr = -np.inf
            best_local_phi = phi[n]

            for phi_candidate in phase_candidates:
                phi_test = phi.copy()
                phi_test[n] = phi_candidate
                Theta_test = np.diag(np.exp(1j * phi_test))
                sr_test = SR_MIMOMAC(Hd, F, G, Theta_test, Q, sigma2n)

                if sr_test > best_local_sr:
                    best_local_sr = sr_test
                    best_local_phi = phi_candidate

            phi[n] = best_local_phi

        Theta = np.diag(np.exp(1j * phi))
        sr = SR_MIMOMAC(Hd, F, G, Theta, Q, sigma2n)
        sr_history.append(sr)

        if sr > best_sr:
            best_sr = sr
            best_phi = phi.copy()

        if iteration > 2 and abs(sr_history[-1] - sr_history[-2]) < tolerance:
            break

    return np.diag(np.exp(1j * best_phi))


def find_lowrank_model():
    patterns = [
        './TrainingDataRepo/Model_M_10_N_30_K_5_Ntx_2_rank16.pt',
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            matches = [m for m in matches if '_NC' not in m]
            if matches:
                matches.sort(key=os.path.getmtime, reverse=True)
                return matches[0]
    return None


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


def load_nn_model(path, M, N, K, Ntx, device):
    if not path or not os.path.exists(path):
        return None, None
    try:
        from Training_fair_low_rank import ImprovedNN_BDRIS

        sd = th.load(path, map_location=device, weights_only=True)
        rank = detect_model_rank(sd, N)

        model = ImprovedNN_BDRIS(
            M=M, N=N, K=K, Ntx=Ntx,
            hidden_dim=1536, num_blocks=6,
            dropout=0.15, use_attention=True,
            rank=rank
        ).to(device)
        model.load_state_dict(sd)
        model.eval()
        return model, rank
    except Exception:
        return None, None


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


def compute_sum_rates_for_pmax(Hd, F, G, K, Ntx, Nrx, M_ris, Pmax, sigma2n,
                               nn_fr, nn_lr, nn_nc, device, Theta_rnd):
    res = {}
    Qiso = [(Pmax / Ntx) * np.eye(Ntx, dtype=complex) for _ in range(K)]
    wfp = {'maxiter': 40, 'threshold': 1e-12}

    Tz = np.zeros((M_ris, M_ris), dtype=complex)
    _, Qnr = iterative_waterfill(Hd, F, G, Tz, Pmax, sigma2n, wfp)
    res['no_ris_wf'] = SR_MIMOMAC(Hd, F, G, Tz, Qnr, sigma2n)

    try:
        Theta_diag_opt = optimize_diagonal_ris_coordinate_descent(
            Hd, F, G, Pmax, sigma2n,
            maxiter=CD_MAXITER,
            num_phases=CD_NUM_PHASES,
            tolerance=CD_TOLERANCE
        )
        _, Qdiag_opt = iterative_waterfill(Hd, F, G, Theta_diag_opt, Pmax, sigma2n, wfp)
        res['diag_opt_wf'] = SR_MIMOMAC(Hd, F, G, Theta_diag_opt, Qdiag_opt, sigma2n)
    except Exception:
        res['diag_opt_wf'] = np.nan

    res['random_iso'] = SR_MIMOMAC(Hd, F, G, Theta_rnd, Qiso, sigma2n)
    _, Qrw = iterative_waterfill(Hd, F, G, Theta_rnd, Pmax, sigma2n, wfp)
    res['random_wf'] = SR_MIMOMAC(Hd, F, G, Theta_rnd, Qrw, sigma2n)

    Qi = np.linalg.qr(np.random.randn(M_ris, M_ris) +
                      1j * np.random.randn(M_ris, M_ris))[0]
    Ti = Qi @ Qi.T
    try:
        _, _, Tmi = OptimizeBDRIS_MIMOMAC(Hd, F, G, Ti, Qiso, sigma2n,
                                          {'maxiter': 200, 'threshold': 1e-3})
        res['mo_iso'] = SR_MIMOMAC(Hd, F, G, Tmi, Qiso, sigma2n)
    except Exception:
        res['mo_iso'] = np.nan

    try:
        _, _, Tm, Qm = OptimizeBDRIS_MIMOMAC_MOItWF(
            Hd, F, G, Ti, Qiso, sigma2n,
            {'maxiter': 30, 'threshold': 1e-3,
             'maxiterMO': 100, 'thresholdMO': 1e-3,
             'maxiterItWF': 40, 'thresholdItWF': 1e-12})
        res['mo_wf'] = SR_MIMOMAC(Hd, F, G, Tm, Qm, sigma2n)
    except Exception:
        res['mo_wf'] = np.nan

    if nn_fr:
        try:
            Tnn = nn_predict_theta(nn_fr, F, G, Hd, device)
            _, Qnn = iterative_waterfill(Hd, F, G, Tnn, Pmax, sigma2n, wfp)
            res['nn_fullrank_wf'] = SR_MIMOMAC(Hd, F, G, Tnn, Qnn, sigma2n)
        except Exception:
            res['nn_fullrank_wf'] = np.nan
    else:
        res['nn_fullrank_wf'] = np.nan

    if nn_lr:
        try:
            Tlr = nn_predict_theta(nn_lr, F, G, Hd, device)
            _, Qlr = iterative_waterfill(Hd, F, G, Tlr, Pmax, sigma2n, wfp)
            res['nn_lowrank_wf'] = SR_MIMOMAC(Hd, F, G, Tlr, Qlr, sigma2n)
        except Exception:
            res['nn_lowrank_wf'] = np.nan
    else:
        res['nn_lowrank_wf'] = np.nan

    if nn_nc:
        try:
            Tnc = nn_predict_theta(nn_nc, F, G, Hd, device)
            _, Qnc = iterative_waterfill(Hd, F, G, Tnc, Pmax, sigma2n, wfp)
            res['nn_nocurr_wf'] = SR_MIMOMAC(Hd, F, G, Tnc, Qnc, sigma2n)
        except Exception:
            res['nn_nocurr_wf'] = np.nan
    else:
        res['nn_nocurr_wf'] = np.nan

    return res


if __name__ == "__main__":
    sigma2n = 10 ** ((-174 + 10 * np.log10(20 * 1e6)) / 10)

    print("Sum Rate vs Pmax Validation")

    Hd_all, F_all, G_all, K, Ntx, Nrx, M_ris, actual = load_channels_from_mat_hdf5(
        MAT_FILENAME, NUM_REALIZATIONS
    )
    print(f"System: K={K}, Ntx={Ntx}, Nrx={Nrx}, N={M_ris}, Realizations={actual}")

    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    nn_fr, fr_rank = load_nn_model(NN_FULLRANK_PATH, Nrx, M_ris, K, Ntx, device)
    if nn_fr:
        print(f"Full-rank model loaded (rank={fr_rank})")

    lr_path = NN_LOWRANK_PATH or find_lowrank_model()
    nn_lr, lr_rank = (None, None)
    if lr_path:
        nn_lr, lr_rank = load_nn_model(lr_path, Nrx, M_ris, K, Ntx, device)
        if nn_lr:
            print(f"Low-rank model loaded (rank={lr_rank})")

    nn_nc, nc_rank = load_nn_model(NN_NOCURR_PATH, Nrx, M_ris, K, Ntx, device)
    if nn_nc:
        print(f"No-curriculum model loaded (rank={nc_rank})")

    Theta_rnds = []
    for _ in range(actual):
        Q = np.linalg.qr(np.random.randn(M_ris, M_ris) +
                         1j * np.random.randn(M_ris, M_ris))[0]
        Theta_rnds.append(Q @ Q.T)

    methods = [
        'nn_fullrank_wf',
        'nn_lowrank_wf',
        'nn_nocurr_wf',
        'mo_wf',
        'mo_iso',
        'diag_opt_wf',
        'random_wf',
        'random_iso',
        'no_ris_wf',
    ]
    results = {m: np.zeros((len(PMAX_DBM_VALUES), actual)) for m in methods}

    for pi, Pdbm in enumerate(PMAX_DBM_VALUES):
        Pmax = 10 ** ((Pdbm - 30) / 10)
        print(f"\nPmax = {Pdbm} dBm")

        for si in range(actual):
            print(f"  Realization {si + 1}/{actual}")

            res = compute_sum_rates_for_pmax(
                Hd_all[si], F_all[si], G_all[si],
                K, Ntx, Nrx, M_ris,
                Pmax, sigma2n,
                nn_fr, nn_lr, nn_nc, device,
                Theta_rnds[si]
            )

            for m in methods:
                results[m][pi, si] = res.get(m, np.nan)

    labels = {
        'nn_fullrank_wf': 'NN + WF',
        'nn_lowrank_wf':  'NN + WF (low-rank)',
        'nn_nocurr_wf':   'NN (No Curr.) + WF',
        'mo_wf':          'MO + WF [5]',
        'mo_iso':         'MO + ISO [5]',
        'diag_opt_wf':    'Diag-RIS + WF [4]',
        'random_wf':      'Random + WF',
        'random_iso':     'Random + ISO',
        'no_ris_wf':      'No RIS + WF',
    }

    if EXPORT_CSV:
        csv_data = []
        for pi, Pdbm in enumerate(PMAX_DBM_VALUES):
            row = [Pdbm] + [np.nanmean(results[m][pi]) for m in methods]
            csv_data.append(row)
        df = pd.DataFrame(csv_data)
        df.to_csv(CSV_FILENAME, index=False, header=False)
        print(f"\nData exported: {CSV_FILENAME}")

    fig, ax = plt.subplots(figsize=(7, 5))

    NavyBlue  = '#000080'
    Sepia     = '#5C3317'
    Violet    = '#8000FF'
    PineGreen = '#01796F'

    styles = {
        'nn_fullrank_wf': {'color': NavyBlue,  'linestyle': '-'},
        'nn_lowrank_wf':  {'color': 'k',       'linestyle': '-'},
        'nn_nocurr_wf':   {'color': NavyBlue,  'linestyle': '--'},
        'mo_wf':          {'color': 'red',     'linestyle': '-'},
        'mo_iso':         {'color': 'orange',  'linestyle': '-'},
        'diag_opt_wf':    {'color': Sepia,     'linestyle': '-'},
        'random_wf':      {'color': Violet,    'linestyle': '-'},
        'random_iso':     {'color': 'cyan',    'linestyle': '-'},
        'no_ris_wf':      {'color': PineGreen, 'linestyle': '-'},
    }

    for m in methods:
        avg = [np.nanmean(results[m][pi]) for pi in range(len(PMAX_DBM_VALUES))]
        if not all(np.isnan(avg)):
            s = styles[m]
            ax.plot(PMAX_DBM_VALUES, avg,
                    color=s['color'],
                    marker='d',
                    linestyle=s['linestyle'],
                    label=labels[m],
                    linewidth=1.8,
                    markersize=6)

    ax.set_xlabel(r'$P_{\mathrm{T}}$ [dBm]', fontsize=11)
    ax.set_ylabel('Achievable sum-rate (bps/Hz)', fontsize=11)
    ax.legend(fontsize=8, loc='upper left', ncol=2, frameon=True)
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.set_xlim([PMAX_DBM_VALUES[0] - 1, PMAX_DBM_VALUES[-1] + 1])

    plt.tight_layout()
    plt.savefig('sum_rate_vs_pmax.png', dpi=300, bbox_inches='tight')
    plt.savefig('sum_rate_vs_pmax.pdf', bbox_inches='tight')
    print("Figure saved: sum_rate_vs_pmax.png / sum_rate_vs_pmax.pdf")
    plt.show()