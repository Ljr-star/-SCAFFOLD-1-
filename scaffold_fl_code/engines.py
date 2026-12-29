"""Learning engines: a NumPy MLP on synthetic data and a PyTorch ResNet-18 on CIFAR-10.

Both engines expose the same interface used by the federated simulator:
flat parameter vectors, per-batch gradients and local SCAFFOLD/FedProx/FedAvg
updates.  The NumPy engine runs anywhere (no download, no GPU) and is the
default for smoke tests; the PyTorch engine reproduces the paper's
CIFAR-10 / ResNet-18 setting.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

from config import Config

# --------------------------------------------------------------------------- #
# Synthetic Non-IID dataset (stand-in for CIFAR-10 when torch is unavailable)
# --------------------------------------------------------------------------- #
def make_synthetic_federated(cfg: Config, seed: int):
    """Dirichlet(alpha) partition of a synthetic 10-class Gaussian dataset."""
    rng = np.random.default_rng(seed)
    n, d, k = cfg.synthetic_samples, cfg.synthetic_dim, cfg.n_classes
    centres = rng.normal(0, 2.2, size=(k, d))
    y = rng.integers(0, k, size=n)
    x = centres[y] + rng.normal(0, cfg.synthetic_noise, size=(n, d))
    n_test = n // 5
    x_tr, y_tr = x[:-n_test], y[:-n_test]
    x_te, y_te = x[-n_test:], y[-n_test:]

    # Dirichlet label skew over the clients
    idx_by_class = [np.where(y_tr == c)[0] for c in range(k)]
    client_idx: List[np.ndarray] = [[] for _ in range(cfg.n_clients)]
    for c in range(k):
        p = rng.dirichlet(np.full(cfg.n_clients, cfg.dirichlet_alpha))
        cuts = (np.cumsum(p) * len(idx_by_class[c])).astype(int)[:-1]
        for i, part in enumerate(np.split(idx_by_class[c], cuts)):
            client_idx[i].append(part)
    client_idx = [np.concatenate(v) if len(v) else np.array([], dtype=int) for v in client_idx]
    # guarantee that every client owns at least a few samples
    for i, idx in enumerate(client_idx):
        if idx.size < 5:
            client_idx[i] = rng.choice(len(y_tr), size=10, replace=False)

    n_by_client = np.array([len(i) for i in client_idx], dtype=np.float64)
    data = [(x_tr[idx], y_tr[idx]) for idx in client_idx]
    return data, (x_te, y_te), n_by_client


# --------------------------------------------------------------------------- #
# NumPy MLP with manual back-propagation
# --------------------------------------------------------------------------- #
class NumpyMLP:
    def __init__(self, in_dim: int, hidden: int, n_classes: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, n_classes))
        self.b2 = np.zeros(n_classes)
        self.shapes = [self.W1.shape, self.b1.shape, self.W2.shape, self.b2.shape]
        self.dim = sum(int(np.prod(s)) for s in self.shapes)

    # -- flatten / unflatten -------------------------------------------------- #
    def flat(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2])

    def load(self, v: np.ndarray) -> None:
        o = 0
        for name, s in zip(("W1", "b1", "W2", "b2"), self.shapes):
            size = int(np.prod(s))
            setattr(self, name, v[o:o + size].reshape(s).copy())
            o += size

    # -- forward / backward ---------------------------------------------------- #
    def logits(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(x @ self.W1 + self.b1, 0.0)
        return h @ self.W2 + self.b2

    def grad(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        z1 = x @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        logits = h @ self.W2 + self.b2
        logits = logits - logits.max(1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        n = x.shape[0]
        dlogits = p
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        gW2 = h.T @ dlogits
        gb2 = dlogits.sum(0)
        dh = dlogits @ self.W2.T
        dz1 = dh * (z1 > 0)
        gW1 = x.T @ dz1
        gb1 = dz1.sum(0)
        return np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        return float((self.logits(x).argmax(1) == y).mean())


def local_update_numpy(model: NumpyMLP, data: Tuple[np.ndarray, np.ndarray], w_start: np.ndarray,
                       c: np.ndarray, c_local: np.ndarray, epochs: int, batch: int,
                       lr: float, wd: float, mu_prox: float, seed: int):
    """Local training with the drift-corrected update of Formula (3).

    Returns (w_end, n_steps, last_grad_norm).  With c = c_local = 0 the rule
    reduces to FedAvg; mu_prox > 0 adds the FedProx proximal term.
    """
    x, y = data
    rng = np.random.default_rng(seed)
    model.load(w_start)
    steps = 0
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            idx = perm[s:s + batch]
            if idx.size == 0:
                continue
            g = model.grad(x[idx], y[idx]) + wd * model.flat()
            if mu_prox > 0:
                g = g + mu_prox * (model.flat() - w_start)
            w = model.flat() - lr * (g - c_local + c)
            model.load(w)
            steps += 1
    return model.flat(), steps


# --------------------------------------------------------------------------- #
# PyTorch ResNet-18 for CIFAR-10 (paper setting)
# --------------------------------------------------------------------------- #
def _build_torch(cfg: Config, seed: int):
    import torch
    import torch.nn as nn
    from torchvision import datasets, models, transforms

    torch.manual_seed(seed)

    def resnet18_cifar(num_classes: int = 10):
        net = models.resnet18(num_classes=num_classes)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net

    model = resnet18_cifar(cfg.n_classes)
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                  (0.2470, 0.2435, 0.2616))])
    train = datasets.CIFAR10(root="./data", train=True, download=True, transform=tf)
    test = datasets.CIFAR10(root="./data", train=False, download=True, transform=tf)

    # Dirichlet Non-IID partition of the 50,000 training images over the clients
    rng = np.random.default_rng(seed)
    targets = np.array(train.targets)
    idx_by_class = [np.where(targets == c)[0] for c in range(cfg.n_classes)]
    client_idx: List[List[int]] = [[] for _ in range(cfg.n_clients)]
    for c in range(cfg.n_classes):
        p = rng.dirichlet(np.full(cfg.n_clients, cfg.dirichlet_alpha))
        cuts = (np.cumsum(p) * len(idx_by_class[c])).astype(int)[:-1]
        for i, part in enumerate(np.split(idx_by_class[c], cuts)):
            client_idx[i].extend(part.tolist())
    for i in range(cfg.n_clients):
        if len(client_idx[i]) < 10:
            client_idx[i] = rng.choice(len(targets), size=20, replace=False).tolist()

    class Subset(torch.utils.data.Dataset):
        def __init__(self, base, indices):
            self.base, self.indices = base, indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            return self.base[self.indices[i]]

    clients = [Subset(train, idx) for idx in client_idx]
    n_by_client = np.array([len(i) for i in client_idx], dtype=np.float64)
    return model, clients, test, n_by_client


def local_update_torch(model, dataset, w_start, c, c_local, epochs: int, batch: int,
                       lr: float, wd: float, mu_prox: float, seed: int, device="cpu"):
    import torch
    import torch.nn.functional as F
    from torch.nn.utils import parameters_to_vector, vector_to_parameters

    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True, generator=g)
    vector_to_parameters(w_start, list(model.parameters()))
    model.train()
    steps = 0
    c_t = torch.as_tensor(c, dtype=torch.float32)
    cl_t = torch.as_tensor(c_local, dtype=torch.float32)
    w0_t = torch.as_tensor(w_start, dtype=torch.float32)
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            model.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            grad = parameters_to_vector([p.grad for p in model.parameters()])
            grad = grad + wd * parameters_to_vector(model.parameters())
            if mu_prox > 0:
                grad = grad + mu_prox * (parameters_to_vector(model.parameters()) - w0_t)
            new_w = parameters_to_vector(model.parameters()) - lr * (grad - cl_t + c_t)
            vector_to_parameters(new_w, list(model.parameters()))
            steps += 1
    return parameters_to_vector(model.parameters()).detach().numpy(), steps


def evaluate_torch(model, test_set, device="cpu") -> float:
    import torch
    from torch.nn.utils import vector_to_parameters

    model.eval()
    loader = torch.utils.data.DataLoader(test_set, batch_size=256)
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb.to(device))
            correct += int((out.argmax(1).cpu() == yb).sum())
            total += len(yb)
    return correct / max(total, 1)
