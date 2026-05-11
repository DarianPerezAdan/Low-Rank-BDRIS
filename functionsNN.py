import torch as th
from collections import deque
import random
import numpy as np
import pickle

from torch_geometric.data import Dataset, Data, DataLoader
from torch_geometric.nn import GCNConv, SAGEConv
from tqdm import tqdm


class NN_model(th.nn.Module):
    def __init__(self, input_size, output_size, M, N, K, Ntx):
        super().__init__()

        self.M = M
        self.N = N
        self.K = K
        self.Ntx = Ntx

        self.current_wf_iter = 0
        self.current_alpha = 1.0

        hidden_layer_size = 1024
        num_residual_blocks = 4

        self.base_input_size = input_size * 2
        self.total_input_size = input_size * 2

        self.input_norm = th.nn.LayerNorm(self.total_input_size)
        self.fc_in = th.nn.Linear(self.total_input_size, 2 * hidden_layer_size)

        self.blocks = th.nn.ModuleList([
            ResidualBlock(2 * hidden_layer_size) for _ in range(num_residual_blocks)
        ])

        self.fc_out = th.nn.Linear(2 * hidden_layer_size, output_size)

        self._initialize_weights()

    def forward(self, Hn, Qtx_batch=None):
        x = th.cat((Hn.real, Hn.imag), dim=1).to(th.float)

        x = self.fc_in(self.input_norm(x))
        for block in self.blocks:
            x = block(x)

        y = self.fc_out(x)

        N = int(self.N)
        y_phases = th.pi * th.tanh(y[:, :N] * 0.1)
        y_Q = y[:, N:]
        return th.cat((y_phases, y_Q), dim=1)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, th.nn.Linear):
                th.nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    if m == self.fc_out:
                        m.bias.data[:self.N].uniform_(-1.0, 1.0)
                        m.bias.data[self.N:].uniform_(-0.1, 0.1)
                    else:
                        fan_in, _ = th.nn.init._calculate_fan_in_and_fan_out(m.weight)
                        bound = 1 / np.sqrt(fan_in)
                        th.nn.init.uniform_(m.bias, -bound, bound)

    def set_wf_iterations(self, num_iter):
        self.current_wf_iter = num_iter

    def set_alpha_weight(self, alpha):
        self.current_alpha = alpha

    def _compute_mimo_loss_fast_isotropic(self, hBS, G_all, Hd_all, Theta, Pmax, sigma2n, device):
        from waterfilling_gpu import compute_sum_rate_gpu

        batch_size = hBS.shape[0]
        M = hBS.shape[1]
        N = hBS.shape[2]
        K = G_all.shape[1]
        Ntx = G_all.shape[2]

        Hd_batch = Hd_all
        F_batch = hBS

        if Theta.dim() == 2:
            Theta_batch = Theta.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            Theta_batch = Theta

        Qtx_iso = (Pmax / Ntx) * th.eye(Ntx, dtype=th.complex64, device=device)
        Qtx_batch = Qtx_iso.unsqueeze(0).unsqueeze(0).repeat(batch_size, K, 1, 1)

        sum_rate = compute_sum_rate_gpu(Hd_batch, F_batch, G_all,
                                        Theta_batch, Qtx_batch, sigma2n)

        loss = -sum_rate.mean()

        return loss

    def _compute_mimo_loss_with_gpu_wf(self, hBS, G_all, Hd_all, Theta, Pmax, sigma2n, device):
        from waterfilling_gpu import iterative_waterfill_gpu_batch_differentiable, compute_sum_rate_gpu

        batch_size = hBS.shape[0]
        M = hBS.shape[1]
        N = hBS.shape[2]
        K = G_all.shape[1]
        Ntx = G_all.shape[2]

        Hd_batch = Hd_all
        F_batch = hBS

        if Theta.dim() == 2:
            Theta_batch = Theta.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            Theta_batch = Theta

        max_wf_iter = max(5, self.current_wf_iter)

        Qtx_batch = iterative_waterfill_gpu_batch_differentiable(
            Hd_batch, F_batch, G_all, Theta_batch,
            Pmax, sigma2n, max_iter=max_wf_iter
        )

        sum_rate = compute_sum_rate_gpu(Hd_batch, F_batch, G_all,
                                        Theta_batch, Qtx_batch, sigma2n)

        loss = -sum_rate.mean()

        return loss

    def _compute_mimo_loss_with_iterative_wf(self, hBS, G_all, Hd_all, Theta, Pmax, sigma2n, device):
        from waterfilling_gpu import iterative_waterfill_gpu_batch, compute_sum_rate_gpu

        batch_size = hBS.shape[0]
        M = hBS.shape[1]
        N = hBS.shape[2]
        K = G_all.shape[1]
        Ntx = G_all.shape[2]

        Hd_batch = Hd_all
        F_batch = hBS

        if Theta.dim() == 2:
            Theta_batch = Theta.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            Theta_batch = Theta

        Qtx_batch = iterative_waterfill_gpu_batch(
            Hd_batch, F_batch, G_all, Theta_batch,
            Pmax, sigma2n, max_iter=40
        )

        sum_rate = compute_sum_rate_gpu(Hd_batch, F_batch, G_all,
                                        Theta_batch, Qtx_batch, sigma2n)

        loss = -sum_rate.mean()

        return loss

    def train_step(self, hBS, G_all, Hd_all, Pmax, sigma2n, device, train_mode):
        batch_size = hBS.shape[0]
        M = hBS.shape[1]
        N = hBS.shape[2]
        K = G_all.shape[1]
        Ntx = G_all.shape[2]

        Qtx_init = (Pmax / Ntx) * th.eye(Ntx, dtype=th.complex64, device=device)
        Qtx_init = Qtx_init.unsqueeze(0).unsqueeze(0).repeat(batch_size, K, 1, 1)

        hBS_flat = hBS.reshape(batch_size, -1)
        G_flat = G_all.reshape(batch_size, -1)
        Hd_flat = Hd_all.reshape(batch_size, -1)
        input_vec = th.cat((hBS_flat, G_flat, Hd_flat), dim=1)

        y = self(input_vec, Qtx_batch=Qtx_init)
        theta = y[:, :N]
        Q_real = y[:, N:].reshape(batch_size, N, N)

        lambdas = th.exp(1j * theta)
        Lambda = th.diag_embed(lambdas)
        Q, _ = th.linalg.qr(Q_real.to(th.cfloat))
        Theta = Q @ Lambda @ Q.transpose(1, 2)

        loss = self._compute_mimo_loss_fast_isotropic(
            hBS, G_all, Hd_all, Theta, Pmax, sigma2n, device
        )

        return loss

    def validate(self, val_loader, train_mode, dict_config, batch_size, use_real_waterfilling=False):
        self.eval()
        device = next(self.parameters()).device

        Pmax = th.tensor(dict_config['Pmax'], device=device, dtype=th.float32)
        sigma2n = th.tensor(dict_config['sigma2n'], device=device, dtype=th.float32)

        total_loss = 0.0

        with th.no_grad():
            for batch in val_loader:
                if batch_size != batch[0].shape[0]:
                    batch_size = batch[0].shape[0]

                match train_mode:
                    case 'self_supervised':
                        hBS, G_all, Hd_all = batch
                        hBS = hBS.to(device)
                        G_all = G_all.to(device)
                        Hd_all = Hd_all.to(device)

                        M = hBS.shape[1]
                        N = hBS.shape[2]
                        K = G_all.shape[1]
                        Ntx = G_all.shape[2]

                        Qtx_init = (Pmax / Ntx) * th.eye(Ntx, dtype=th.complex64, device=device)
                        Qtx_init = Qtx_init.unsqueeze(0).unsqueeze(0).repeat(batch_size, K, 1, 1)

                        hBS_flat = hBS.reshape(batch_size, -1)
                        G_flat = G_all.reshape(batch_size, -1)
                        Hd_flat = Hd_all.reshape(batch_size, -1)

                        input_vec = th.cat((hBS_flat, G_flat, Hd_flat), dim=1)

                        y = self(input_vec, Qtx_batch=Qtx_init)

                        theta = y[:, :N]
                        Q_real = y[:, N:].reshape(batch_size, N, N)

                        lambdas = th.exp(1j * theta)
                        Lambda = th.diag_embed(lambdas)
                        Q, _ = th.linalg.qr(Q_real.to(th.cfloat))
                        Theta = Q @ Lambda @ Q.transpose(1, 2)

                        if use_real_waterfilling:
                            loss = self._compute_mimo_loss_with_iterative_wf(
                                hBS, G_all, Hd_all, Theta, Pmax, sigma2n, device
                            )
                        else:
                            loss = self._compute_mimo_loss_with_gpu_wf(
                                hBS, G_all, Hd_all, Theta, Pmax, sigma2n, device
                            )

                    case 'supervised':
                        hBS, G_all, Hd_all, Theta_target = batch
                        hBS = hBS.to(device)
                        G_all = G_all.to(device)
                        Hd_all = Hd_all.to(device)
                        Theta_target = Theta_target.to(device)

                        M = hBS.shape[1]
                        N = hBS.shape[2]
                        K = G_all.shape[1]
                        Ntx = G_all.shape[2]

                        hBS_flat = hBS.reshape(batch_size, -1)
                        G_flat = G_all.reshape(batch_size, -1)
                        Hd_flat = Hd_all.reshape(batch_size, -1)

                        input_vec = th.cat((hBS_flat, G_flat, Hd_flat), dim=1)

                        y = self(input_vec)

                        theta = y[:, :N]
                        Q_real = y[:, N:].reshape(batch_size, N, N)

                        lambdas = th.exp(1j * theta)
                        Lambda = th.diag_embed(lambdas)
                        Q, _ = th.linalg.qr(Q_real.to(th.cfloat))
                        Theta = Q @ Lambda @ Q.transpose(1, 2)

                        loss = th.norm(Theta - Theta_target, p='fro', dim=(1, 2)).mean()

                    case _:
                        raise ValueError('Invalid training mode')

                total_loss += loss.item()

        return total_loss / len(val_loader)

    def save_model(self, file_path):
        th.save(self.state_dict(), file_path)

    def load_model(self, file_path):
        self.load_state_dict(th.load(file_path, weights_only=True))
        self.eval()


class ResidualBlock(th.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = th.nn.Linear(dim, dim)
        self.fc2 = th.nn.Linear(dim, dim)
        self.norm1 = th.nn.LayerNorm(dim)
        self.norm2 = th.nn.LayerNorm(dim)
        self.act = th.nn.GELU()
        self.dropout = th.nn.Dropout(p=0.2)

    def forward(self, x):
        residual = x
        out = self.act(self.norm1(self.fc1(x)))
        out = self.dropout(out)
        out = self.norm2(self.fc2(out))
        return self.act(out + residual)


class self_supervised_Dataset(Dataset):
    def __init__(self, dict_conf=None):
        super().__init__()
        self.data_list = []
        self.dict_conf = dict_conf

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    def add_sample(self, hBS, G_all, Hd_all):
        assert len(hBS.shape) == 2, f"hBS should be (M, N), got {hBS.shape}"
        assert len(G_all.shape) == 3, f"G_all should be (K, Ntx, N), got {G_all.shape}"
        assert len(Hd_all.shape) == 3, f"Hd_all should be (K, M, Ntx), got {Hd_all.shape}"

        if not th.all(th.isfinite(hBS)):
            return
        if not th.all(th.isfinite(G_all)):
            return
        if not th.all(th.isfinite(Hd_all)):
            return

        self.data_list.append((hBS, G_all, Hd_all))

    def combine(self, origen_filenames, destination_filename):
        data = th.load(origen_filenames[0])
        self.data_list = data['data_list']
        for file in origen_filenames[1:]:
            data = th.load(file)
            self.data_list += data['data_list']
        self.save(destination_filename)

    def save(self, file_path):
        th.save({'data_list': self.data_list, 'dict_config': self.dict_conf}, file_path)

    def load(self, file_path):
        data = th.load(file_path, weights_only=False)
        self.data_list = data['data_list']
        self.dict_conf = data['dict_config']


class supervised_Dataset(Dataset):
    def __init__(self, dict_conf=None):
        super().__init__()
        self.data_list = []
        self.dict_conf = dict_conf

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    def add_sample(self, hBS, G_all, Hd_all, Theta_target):
        self.data_list.append((hBS, G_all, Hd_all, Theta_target))

    def combine(self, origen_filenames, destination_filename):
        data = th.load(origen_filenames[0])
        self.data_list = data['data_list']
        for file in origen_filenames[1:]:
            data = th.load(file)
            self.data_list += data['data_list']
        self.save(destination_filename)

    def save(self, file_path):
        th.save({'data_list': self.data_list, 'dict_config': self.dict_conf}, file_path)

    def load(self, file_path):
        data = th.load(file_path, weights_only=False)
        self.data_list = data['data_list']
        self.dict_conf = data['dict_config']