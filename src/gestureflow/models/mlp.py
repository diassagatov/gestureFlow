"""Neural networks on landmarks (PyTorch training, NumPy inference).

Training uses PyTorch with geometric augmentation. After training the
weights are copied into plain NumPy arrays, so the live app runs the network
without importing torch (smaller install, sub-millisecond latency).
"""
from __future__ import annotations

import copy

import numpy as np

from ..landmarks import full_features
from .base import GestureModel


def augment_batch(x, rot_deg: float = 15.0, scale: float = 0.1, aspect: float = 0.1,
                  noise: float = 0.02, gen=None):
    """Random small rotation, scale, aspect stretch and joint jitter on (B, 42) torch tensors."""
    import torch

    b = x.shape[0]
    pts = x.view(b, 21, 2)
    th = (torch.rand(b, generator=gen) * 2 - 1) * np.radians(rot_deg)
    c, s = torch.cos(th), torch.sin(th)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)  # (b,2,2)
    sc = 1 + (torch.rand(b, 1, 1, generator=gen) * 2 - 1) * scale
    asp = 1 + (torch.rand(b, 1, 2, generator=gen) * 2 - 1) * aspect
    pts = torch.einsum("bij,bkj->bki", R, pts) * sc * asp
    pts = pts + torch.randn(pts.shape, generator=gen) * noise
    pts = pts - pts[:, :1, :]  # keep the wrist at the origin, as in normalize_landmarks
    return pts.reshape(b, 42)


def _engineered_torch(x):
    """Torch version of landmarks.full_features so augmentation can happen before featurisation."""
    import torch

    pts = x.view(-1, 21, 2)
    chains = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    tips = (4, 8, 12, 16, 20)
    feats = []

    def ang(a, b, c):
        ba, bc = a - b, c - b
        cos = (ba * bc).sum(-1) / (ba.norm(dim=-1) * bc.norm(dim=-1) + 1e-8)
        return torch.arccos(cos.clamp(-1, 1))

    for ch in chains:
        j = (0,) + ch
        for k in range(1, 4):
            feats.append(ang(pts[:, j[k - 1]], pts[:, j[k]], pts[:, j[k + 1]]))
    for i in range(5):
        for k in range(i + 1, 5):
            feats.append((pts[:, tips[i]] - pts[:, tips[k]]).norm(dim=-1))
    for t in tips:
        feats.append(pts[:, t].norm(dim=-1))
    for ch in chains:
        d = pts[:, ch[-1]] - pts[:, ch[0]]
        a = torch.atan2(d[:, 1], d[:, 0])
        feats.append(torch.sin(a)); feats.append(torch.cos(a))
    return torch.cat([x, torch.stack(feats, 1)], 1)


class MLPModel(GestureModel):
    family = "neural"

    def __init__(self, hidden=(256, 128), dropout: float = 0.2, features: str = "full",
                 augment: bool = True, epochs: int = 60, lr: float = 2e-3, batch: int = 256,
                 weight_decay: float = 1e-4, patience: int = 10, seed: int = 0):
        self.hidden = tuple(hidden)
        self.dropout = dropout
        self.features = features
        self.augment = augment
        self.epochs = epochs
        self.lr = lr
        self.batch = batch
        self.weight_decay = weight_decay
        self.patience = patience
        self.seed = seed
        arch = "x".join(map(str, self.hidden))
        self.name = f"MLP {arch} [{features}{', aug' if augment else ''}]"
        self.history: list[dict] = []
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        self.mean = self.std = None

    # ------------------------------------------------------------ training
    def _featurise_torch(self, x):
        return _engineered_torch(x) if self.features == "full" else x

    def fit(self, X, y, X_val=None, y_val=None):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)
        F = self._featurise_torch(Xt)
        # constant features (wrist = origin) must not be divided by ~0
        mean, std = F.mean(0), F.std(0).clamp_min(1e-2)
        self.mean, self.std = mean.numpy(), std.numpy()

        dims = [F.shape[1], *self.hidden]
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(self.dropout)]
        mods += [nn.Linear(dims[-1], 5)]
        net = nn.Sequential(*mods)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        # class weights: 'other' is larger than each command class
        counts = torch.bincount(yt, minlength=5).float()
        loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (5 * counts)), label_smoothing=0.05)

        if X_val is not None:
            Fv = (self._featurise_torch(torch.tensor(X_val, dtype=torch.float32)) - mean) / std
            yv = torch.tensor(y_val, dtype=torch.long)
        best, best_state, bad = -1.0, None, 0
        n = len(Xt)
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(n, generator=gen)
            tot = 0.0
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                xb = Xt[idx]
                if self.augment:
                    xb = augment_batch(xb, gen=gen)
                fb = (self._featurise_torch(xb) - mean) / std
                loss = loss_fn(net(fb), yt[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(idx)
            sched.step()
            rec = {"epoch": ep + 1, "train_loss": tot / n}
            if X_val is not None:
                net.eval()
                with torch.no_grad():
                    lv = net(Fv)
                    rec["val_loss"] = float(loss_fn(lv, yv))
                    pred = lv.argmax(1).numpy()
                from sklearn.metrics import f1_score
                rec["val_f1"] = float(f1_score(y_val, pred, average="macro"))
                if rec["val_f1"] > best:
                    best, best_state, bad = rec["val_f1"], copy.deepcopy(net.state_dict()), 0
                else:
                    bad += 1
            self.history.append(rec)
            if X_val is not None and bad >= self.patience:
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.layers = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                       for m in net if isinstance(m, nn.Linear)]
        return self

    # ------------------------------------------------------------ inference (NumPy only)
    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32).reshape(-1, 42)
        h = full_features(X) if self.features == "full" else X
        h = (h - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        h = h - h.max(1, keepdims=True)
        e = np.exp(h)
        return (e / e.sum(1, keepdims=True)).astype(np.float32)
