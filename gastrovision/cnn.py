"""Model 2: ImageNet-pretrained MobileNetV2 fine-tuned for the eight Kvasir classes."""
from __future__ import annotations

import copy
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2 as T

from .config import CLASSES, CNN_MODEL_PATH, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, SEED

NORMALIZE = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

TRAIN_TF = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.15, contrast=0.15),  # no hue shift: colour (dye) is diagnostic
    T.ToDtype(torch.float32, scale=True),
    NORMALIZE,
])
EVAL_TF = T.Compose([T.ToDtype(torch.float32, scale=True), NORMALIZE])


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CachedImages(Dataset):
    """Reads the pre-resized uint8 cache (N, 224, 224, 3)."""

    def __init__(self, images: np.ndarray, idx: np.ndarray, labels: np.ndarray, train: bool):
        self.images, self.idx, self.labels = images, idx, labels
        self.tf = TRAIN_TF if train else EVAL_TF

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        x = torch.from_numpy(np.array(self.images[self.idx[k]])).permute(2, 0, 1)  # CHW uint8
        return self.tf(x), int(self.labels[k])


def _ensure_ca_bundle() -> None:
    """python.org macOS builds ship without a CA store; use certifi's if present."""
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass


def build_model(num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    if pretrained:
        _ensure_ca_bundle()
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    return model


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def _loaders(images, df, batch_size):
    def ds(split, train):
        idx = df.index[df["split"] == split].to_numpy()
        return CachedImages(images, idx, df.loc[idx, "label_idx"].to_numpy(), train)

    g = torch.Generator().manual_seed(SEED)
    train_dl = DataLoader(ds("train", True), batch_size=batch_size, shuffle=True, generator=g, num_workers=0)
    val_dl = DataLoader(ds("val", False), batch_size=128, shuffle=False, num_workers=0)
    return train_dl, val_dl


def train_one_config(images, df, lr: float, epochs: int, batch_size: int = 48, weight_decay: float = 1e-4,
                     device=None, log=print, max_batches: int | None = None):
    """Full fine-tuning with AdamW + cosine schedule. The checkpoint with the best
    validation macro-F1 is kept (early-stopping style model selection)."""
    device = device or get_device()
    seed_everything()
    model = build_model().to(device)
    train_dl, val_dl = _loaders(images, df, batch_size)
    y_val = val_dl.dataset.labels

    # Lower LR for the pretrained backbone than for the new head.
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": lr * 0.3},
        {"params": model.classifier.parameters(), "lr": lr},
    ], weight_decay=weight_decay)
    steps = epochs * (max_batches or len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr * 0.3, lr], total_steps=steps, pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best = [], {"val_macro_f1": -1}
    for epoch in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for b, (x, y) in enumerate(train_dl):
            if max_batches and b >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        pred = predict_logits(model, val_dl, device).argmax(1)
        row = {
            "lr": lr, "epoch": epoch, "train_loss": tot / max(n, 1),
            "val_accuracy": accuracy_score(y_val, pred),
            "val_macro_f1": f1_score(y_val, pred, average="macro"),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        log(f"  lr={lr:g} epoch {epoch}/{epochs} loss={row['train_loss']:.4f} "
            f"val_acc={row['val_accuracy']:.4f} val_macroF1={row['val_macro_f1']:.4f} ({row['seconds']}s)")
        if row["val_macro_f1"] > best["val_macro_f1"]:
            best = {**row, "state_dict": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})}
    return best, history


def tune_and_train(images, df, grid_lr=(1e-3, 3e-4), epochs: int = 8, log=print, **kw):
    """Select learning rate (and best epoch) on the validation split."""
    all_hist, best = [], None
    for lr in grid_lr:
        log(f"MobileNetV2 fine-tuning, lr={lr:g}")
        b, hist = train_one_config(images, df, lr, epochs, log=log, **kw)
        all_hist += hist
        if best is None or b["val_macro_f1"] > best["val_macro_f1"]:
            best = b
    return best, all_hist


def save_cnn(best: dict, history: list, train_seconds: float, epochs: int, path=CNN_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best["state_dict"],
        "classes": CLASSES,
        "image_size": IMAGE_SIZE,
        "selected": {k: v for k, v in best.items() if k != "state_dict"},
        "history": history,
        "epochs_per_config": epochs,
        "train_seconds": train_seconds,
    }, path)


def load_cnn(path=CNN_MODEL_PATH, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_proba(model: nn.Module, img_rgb: np.ndarray) -> np.ndarray:
    """One preprocessed uint8 RGB image -> softmax probabilities (CPU)."""
    # Copy: arrays from PIL / memmaps are read-only, which torch.from_numpy warns about.
    x = EVAL_TF(torch.from_numpy(np.array(img_rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1)).unsqueeze(0)
    return torch.softmax(model(x), dim=1)[0].numpy()
