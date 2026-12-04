# Fairness-Aware Low-Rank BD-RIS Design via Curriculum Self-Supervised Learning

This repository contains the code accompanying the paper:

> D. Pérez-Adán, D. Pereira-Ruisánchez, Ó. Fresnedo, I. Santamaria, L. Castedo,
> and J. S. Thompson, "Fairness-Aware Low-Rank BD-RIS Design via Curriculum
> Self-Supervised Learning", *IEEE Wireless Communications Letters*.

The proposed approach trains a neural network to predict a unitary symmetric
BD-RIS scattering matrix Theta given the wireless channels in a multi-user
MIMO uplink. The network is trained in a self-supervised manner with a
curriculum strategy that gradually introduces waterfilling-based precoding,
and supports a low-rank parameterization of Theta. An optional fairness term
(min-rate, proportional, or Jain) can be added to the loss.

## Repository structure

```
├── MIMO_RIS_MU_batch.m              Channel generation (QuaDRiGa, 3GPP UMa)
├── SampleGeneration.py              Convert .mat channel file to PyTorch dataset
├── Training_fair_low_rank.py        Training (curriculum + fairness + low-rank)
├── functionsNN.py                   Dataset classes
│
├── SR_MIMOMAC.py                    Sum-rate computation for MIMO-MAC + BD-RIS
├── waterfilling.py                  Basic water-filling
├── waterfilling_gpu.py              Batch GPU iterative water-filling
├── iterative_waterfill.py           CPU iterative water-filling for the MAC
├── OptimizeBDRIS_MIMOMAC_MO.py      Manifold Optimization baseline
├── OptimizeBDRIS_MIMOMAC_MOItWF.py  Joint MO + iterative WF baseline
│
├── validation_vs_pmax.py            Figure 4: sum-rate vs transmit power
├── validation_cdf_fairness.py       Figure 5: CDF of user rates (fairness sweep)
│
├── requirements.txt                 Python dependencies
└── README.md                        This file
```

## Requirements

- Python 3.10 or later.
- A CUDA-capable GPU is strongly recommended for training.
- MATLAB R2022a or later with the QuaDRiGa channel model
  (https://quadriga-channel-model.de) for channel generation.

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

## Reproducing the figures with pre-trained models

The trained models and channel datasets used in the paper are hosted at
Zenodo:

> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20123546.svg)](https://doi.org/10.5281/zenodo.20123546)

Download the archive and place its contents in the repository root to skip
the channel generation, dataset preparation, and training steps and
reproduce Figures 4 and 5 directly. The released package contains:

- `PaperWCL_sim.mat`: 1000 channel realizations used to evaluate the figures.
- `paperWCL.mat`: 100,000 channel realizations used as the training set.
- `TrainingDataRepo/`: contains the PyTorch dataset
  (`Dataset_M_10_N_30_K_5_Ntx_2_realiz_100000_self_supervised.pt`) and the
  trained checkpoints for Figure 4 (full-rank, low-rank, and the
  no-curriculum baseline) and Figure 5 (low-rank with
  $\lambda \in \{0, 0.1, 0.3, 0.5, 0.7\}$).

## Reproducing the results from scratch

### 1. Generate channels (MATLAB)

Open `MIMO_RIS_MU_batch.m`, set `quadriga_path` to your QuaDRiGa installation
directory, and run. The script produces `PaperWCL_sim.mat` containing 1000
channel realizations by default. Increase `N_realizations` to 100000 for the
full training set used in the paper.

### 2. Convert to PyTorch dataset

```bash
python SampleGeneration.py
```

This reads the `.mat` file and writes
`./TrainingDataRepo/Dataset_M_<M>_N_<N>_K_<K>_Ntx_<Ntx>_realiz_<R>_self_supervised.pt`.

### 3. Train the network

Edit the configuration block at the top of `Training_fair_low_rank.py` to
choose:

- `LOW_RANK_THETA`: `'full'`, `'auto'` (rank inferred from the channels),
  or an integer.
- `FAIRNESS_TYPE`: `None`, `'minrate'`, `'proportional'`, or `'jain'`.
- `FAIRNESS_WEIGHT`: e.g. 0.1, 0.3, 0.5, 0.7 (or 0 to disable).
- `USE_CURRICULUM`: `True` for the full curriculum schedule, `False` for the
  ablation reported in the paper (no curriculum, detached water-filling
  from epoch 0).

Then run:

```bash
python Training_fair_low_rank.py
```

The best checkpoint (highest validation sum-rate with full water-filling)
is saved to `./TrainingDataRepo/`. The filename encodes the configuration,
e.g. `Model_M_10_N_30_K_5_Ntx_2_rank16_minratef5.pt`.

### 4. Generate the figures

For the sum-rate vs transmit power figure:

```bash
python validation_vs_pmax.py
```

For the CDF of user rates with the fairness sweep:

```bash
python validation_cdf_fairness.py
```

Both scripts read the trained checkpoints from `./TrainingDataRepo/` and
write a CSV file with the data and a PNG figure.

## Reproducing different system sizes

To run the experiments with a different number of RIS elements N (e.g.
N=60 or N=90), update the value in three files:

1. `MIMO_RIS_MU_batch.m`: set `NaRIS = <new_N>`.
2. `SampleGeneration.py`: rename `MAT_FILENAME` if needed.
3. `Training_fair_low_rank.py`: set `N = <new_N>`.

Then regenerate the dataset and retrain.

## Citation

If you use this code, please cite:

```bibtex
@article{PerezAdan2026Fairness,
  author  = {P{\'e}rez-Ad{\'a}n, Darian and Pereira-Ruis{\'a}nchez, Dariel and Fresnedo, {\'O}scar and Santamaria, Ignacio and Castedo, Luis and Thompson, John S.},
  title   = {Fairness-Aware Low-Rank {BD-RIS} Design via Curriculum Self-Supervised Learning},
  journal = {IEEE Wireless Communications Letters},
  year    = {2026}
}
```

## License

Released under the MIT License (see `LICENSE`).
