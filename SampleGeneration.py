import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch as th
import math
import random
import numpy as np
import h5py
from scipy.linalg import sqrtm, svd

from datetime import datetime
from functionsNN import self_supervised_Dataset, supervised_Dataset
from OptimizeBDRIS_MIMOMAC_MOItWF import OptimizeBDRIS_MIMOMAC_MOItWF
from tqdm import tqdm
import time


MAT_FILENAME = 'paperWCL.mat'
NUM_REALIZATIONS_TO_USE = 100000
LOAD_CHUNK_SIZE = 2500

sample_mode = 'self_supervised'

Testing = True

# System parameters
PmaxdBm = 10
Pmax = 10 ** ((PmaxdBm - 30) / 10)
B = 20
NF = 0
noiseVariancedBm = -174 + 10 * np.log10(B * 10 ** 6) + NF
sigma2n = 10 ** (noiseVariancedBm / 10)


def load_channels_from_mat_mimo_optimized(filename, num_realizations=None, chunk_size=1000):


    print(f"Loading MIMO channels from {filename} (optimized mode)...")
    start_time = time.time()

    with h5py.File(filename, 'r') as f:
        K = int(f['K'][0, 0])
        M = int(f['NaBS'][0, 0])
        N = int(f['NaRIS'][0, 0])
        Ntx = int(f['NaUe'][0, 0])
        total_realizations = int(f['N_realizations'][0, 0])

        if num_realizations is None:
            actual_realizations = total_realizations
        else:
            actual_realizations = min(num_realizations, total_realizations)

        print(f"  Total in file: {total_realizations}")
        print(f"  Loading: {actual_realizations} realizations")
        print(f"  K={K}, M={M}, N={N}, Ntx={Ntx}")


        hBS_all = np.zeros((actual_realizations, M, N), dtype=complex)
        G_all = np.zeros((actual_realizations, K, Ntx, N), dtype=complex)
        Hd_all = np.zeros((actual_realizations, K, M, Ntx), dtype=complex)


        num_chunks = (actual_realizations + chunk_size - 1) // chunk_size

        for chunk_idx in tqdm(range(num_chunks), desc="Loading chunks", unit="chunk"):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, actual_realizations)


            hBS_real = f['hBS']['real'][start_idx:end_idx, :, :]
            hBS_imag = f['hBS']['imag'][start_idx:end_idx, :, :]
            hBS_all[start_idx:end_idx, :, :] = hBS_real + 1j * hBS_imag


            H_K_real = f['H_K']['real'][start_idx:end_idx, :, :]
            H_K_imag = f['H_K']['imag'][start_idx:end_idx, :, :]
            H_K_full = H_K_real + 1j * H_K_imag

            # Split by user and transpose
            for k in range(K):
                col_start = k * Ntx
                col_end = (k + 1) * Ntx
                G_all[start_idx:end_idx, k, :, :] = np.transpose(
                    H_K_full[:, :, col_start:col_end], (0, 2, 1)
                )


            Hd_real = f['Hd']['real'][start_idx:end_idx, :, :]
            Hd_imag = f['Hd']['imag'][start_idx:end_idx, :, :]
            Hd_full = Hd_real + 1j * Hd_imag


            for k in range(K):
                col_start = k * Ntx
                col_end = (k + 1) * Ntx
                Hd_all[start_idx:end_idx, k, :, :] = Hd_full[:, :, col_start:col_end]



    load_time = time.time() - start_time
    print(f"  Loading completed in {load_time:.2f} seconds")

    return hBS_all, G_all, Hd_all, K, M, N, Ntx, actual_realizations



print("=" * 70)
print("MIMO Sample Generation from .mat File")
print("=" * 70)
print(f"Configuration:")
print(f"  .mat file: {MAT_FILENAME}")
print(f"  Realizations to use: {NUM_REALIZATIONS_TO_USE}")
print(f"  Sample mode: {sample_mode}")
print("=" * 70)

overall_start = time.time()
hBS_all, G_all, Hd_all, K, M, N, Ntx, actual_realizations = load_channels_from_mat_mimo_optimized(
    MAT_FILENAME, NUM_REALIZATIONS_TO_USE, LOAD_CHUNK_SIZE)

print(f"\nLoaded channels:")
print(f"  K (users): {K}")
print(f"  M (BS antennas): {M}")
print(f"  N (RIS elements): {N}")
print(f"  Ntx (TX antennas per user): {Ntx}")
print(f"  Realizations loaded: {actual_realizations}")

# Create dataset
match sample_mode:
    case 'self_supervised':
        dict_config = {'Pmax': Pmax, 'sigma2n': sigma2n}
        dataset = self_supervised_Dataset(dict_config)
    case 'supervised':
        dict_config = {'Pmax': Pmax, 'sigma2n': sigma2n}
        dataset = supervised_Dataset(dict_config)
    case _:
        raise ValueError('Invalid sample mode')

if Testing:
    seed = 0
    np.random.seed(seed)
    random.seed(seed)
    th.manual_seed(seed)

print("\n" + "=" * 70)
print("Processing channel realizations...")
print("=" * 70)

processing_start = time.time()
samples_added = 0
samples_skipped = 0

for realization_idx in tqdm(range(actual_realizations), desc="Processing realizations"):

    hBS = hBS_all[realization_idx, :, :]  # (M, N)
    G_sample = G_all[realization_idx, :, :, :]  # (K, Ntx, N)
    Hd_sample = Hd_all[realization_idx, :, :, :]  # (K, M, Ntx)

    # Verify shapes on first sample
    if realization_idx == 0:
        print(f"\nFirst sample shapes:")
        print(f"  hBS: {hBS.shape} (expected: ({M}, {N}))")
        print(f"  G_sample: {G_sample.shape} (expected: ({K}, {Ntx}, {N}))")
        print(f"  Hd_sample: {Hd_sample.shape} (expected: ({K}, {M}, {Ntx}))")
        print(f"  hBS norm: {np.linalg.norm(hBS):.4f}")
        print(f"  G_sample norm: {np.linalg.norm(G_sample):.4f}")
        print(f"  Hd_sample norm: {np.linalg.norm(Hd_sample):.4f}")


    if not np.all(np.isfinite(hBS)):
        print(f"\nWARNING: NaN/Inf in hBS for realization {realization_idx}, skipping")
        samples_skipped += 1
        continue
    if not np.all(np.isfinite(G_sample)):
        print(f"\nWARNING: NaN/Inf in G_sample for realization {realization_idx}, skipping")
        samples_skipped += 1
        continue
    if not np.all(np.isfinite(Hd_sample)):
        print(f"\nWARNING: NaN/Inf in Hd_sample for realization {realization_idx}, skipping")
        samples_skipped += 1
        continue

    match sample_mode:
        case 'self_supervised':

            dataset.add_sample(
                th.tensor(hBS, dtype=th.cfloat),
                th.tensor(G_sample, dtype=th.cfloat),
                th.tensor(Hd_sample, dtype=th.cfloat)
            )
            samples_added += 1

        case 'supervised':

            F = hBS  # (M, N)
            Hd_list = []
            G_list = []
            for k in range(K):
                Hd_k = Hd_sample[k, :, :].T
                G_k = G_sample[k, :, :]
                Hd_list.append(Hd_k)
                G_list.append(G_k)
            Q_init = np.linalg.qr(np.random.randn(N, N) + 1j * np.random.randn(N, N))[0]
            ThetaInit = Q_init @ Q_init.T

            Qtx_init = [(Pmax / Ntx) * np.eye(Ntx, dtype=complex) for _ in range(K)]

            opt_params = {
                'maxiter': 30,
                'threshold': 1e-3,
                'maxiterMO': 100,
                'thresholdMO': 1e-3,
                'maxiterItWF': 100,
                'thresholdItWF': 1e-12
            }

            try:
                Cfinal, Ctotal, Theta_opt, Qtx_opt = OptimizeBDRIS_MIMOMAC_MOItWF(
                    Hd_list, F, G_list, ThetaInit, Qtx_init, sigma2n, opt_params)

                if np.linalg.norm(Theta_opt) < 1000:
                    dataset.add_sample(
                        th.tensor(hBS, dtype=th.cfloat),
                        th.tensor(G_sample, dtype=th.cfloat),
                        th.tensor(Hd_sample, dtype=th.cfloat),
                        th.tensor(Theta_opt, dtype=th.cfloat)
                    )
                    samples_added += 1
                else:
                    samples_skipped += 1
            except Exception as e:
                if realization_idx < 10:
                    print(f"\nWarning: Optimization failed for realization {realization_idx + 1}: {e}")
                samples_skipped += 1
                continue

        case _:
            raise ValueError('Invalid sample mode')

processing_time = time.time() - processing_start

print("\n" + "=" * 70)
print("Saving dataset...")
print("=" * 70)

file_name = (
    f'./TrainingDataRepo/Dataset_M_{M}_N_{N}_K_{K}_Ntx_{Ntx}_realiz_{actual_realizations}_{sample_mode}.pt'
)

dataset.save(file_name)

print(f" Dataset saved to: {file_name}")
print(f" Total samples in dataset: {samples_added}")
if samples_skipped > 0:
    print(f" Samples skipped: {samples_skipped}")

total_time = time.time() - overall_start

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Source: {MAT_FILENAME}")
print(f"Realizations processed: {actual_realizations}")
print(f"Samples added: {samples_added}")
print(f"Samples skipped: {samples_skipped}")
print(f"Sample mode: {sample_mode}")
print(f"System: K={K}, M={M}, N={N}, Ntx={Ntx}")
print(f"Output: {file_name}")
print()
print("TIMING:")
print(f"  Loading time: {time.time() - overall_start - processing_time:.2f} seconds")
print(f"  Processing time: {processing_time:.2f} seconds")
print(f"  Total time: {total_time:.2f} seconds")
print("=" * 70)