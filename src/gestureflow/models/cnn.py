"""Image CNNs on hand crops (transfer learning from ImageNet, CPU fine-tuning)."""
from __future__ import annotations

import copy
import io

import numpy as np

from .base import GestureModel

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ARCH_NAMES = {"mobilenet_v3_small": "MobileNetV3-Small", "resnet18": "ResNet-18",
              "efficientnet_b0": "EfficientNet-B0"}


def build(arch: str, n_classes: int = 5, pretrained: bool = True):
    import torchvision.models as tvm
    from torch import nn

    if arch == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    elif arch == "resnet18":
        m = tvm.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    else:
        raise ValueError(arch)
    return m


class CNNModel(GestureModel):
    family = "cnn-image"
    input_kind = "image"

    def __init__(self, arch: str = "mobilenet_v3_small", size: int = 128, epochs: int = 8,
                 lr: float = 1e-3, batch: int = 32, seed: int = 0):
        self.arch, self.size, self.epochs, self.lr, self.batch, self.seed = arch, size, epochs, lr, batch, seed
        self.name = f"{ARCH_NAMES[arch]} (hand crop {size}px)"
        self.history: list[dict] = []
        self._state = None
        self._net = None

    def _prep(self, X, train=False, gen=None):
        import torch
        import torch.nn.functional as F

        x = torch.tensor(np.asarray(X, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
        if train:
            b = x.shape[0]
            # random resized crop (scale 0.8-1) + flip + colour jitter
            theta = torch.zeros(b, 2, 3)
            s = 0.8 + 0.2 * torch.rand(b, generator=gen)
            theta[:, 0, 0] = s * torch.where(torch.rand(b, generator=gen) < 0.5, -1.0, 1.0)
            theta[:, 1, 1] = s
            theta[:, :, 2] = (torch.rand(b, 2, generator=gen) * 2 - 1) * (1 - s[:, None])
            grid = F.affine_grid(theta, (b, 3, self.size, self.size), align_corners=False)
            x = F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")
            x = x * (0.75 + 0.5 * torch.rand(b, 1, 1, 1, generator=gen)) + (torch.rand(b, 1, 1, 1, generator=gen) - 0.5) * 0.2
            x = x.clamp(0, 1)
        else:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]

    def fit(self, X, y, X_val=None, y_val=None):
        import torch
        from sklearn.metrics import f1_score
        from torch import nn

        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        net = build(self.arch)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = self.epochs * int(np.ceil(len(y) / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y, dtype=torch.long)
        best, best_state = -1, None
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(len(y), generator=gen).numpy()
            tot = 0.0
            for i in range(0, len(y), self.batch):
                idx = perm[i:i + self.batch]
                xb = self._prep(X[idx], train=True, gen=gen)
                loss = loss_fn(net(xb), yt[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.item() * len(idx)
            rec = {"epoch": ep + 1, "train_loss": tot / len(y)}
            if X_val is not None:
                self._net = net.eval()
                pv = self.predict_proba(X_val)
                rec["val_f1"] = float(f1_score(y_val, pv.argmax(1), average="macro"))
                if rec["val_f1"] > best:
                    best, best_state = rec["val_f1"], copy.deepcopy(net.state_dict())
            self.history.append(rec)
            print(f"      epoch {ep + 1}: {rec}")
        if best_state is not None:
            net.load_state_dict(best_state)
        self._net = net.eval()
        self._state = net.state_dict()
        return self

    def _ensure_net(self):
        if self._net is None:
            net = build(self.arch, pretrained=False)
            net.load_state_dict(self._state)
            self._net = net.eval()

    def predict_proba(self, X):
        import torch

        self._ensure_net()
        out = []
        with torch.inference_mode():
            for i in range(0, len(X), 64):
                out.append(torch.softmax(self._net(self._prep(X[i:i + 64])), 1).numpy())
        return np.concatenate(out).astype(np.float32)

    def size_bytes(self) -> int:
        import torch

        buf = io.BytesIO()
        torch.save(self._state, buf)
        return buf.tell()

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_net"] = None
        return d
