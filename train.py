
# -*- coding: utf-8 -*-
"""
Treino U-Net com validação opcional.
- Lê automatic. data/imgs & data/masks
- Se existir data/val/imgs & data/val/masks, calcula val loss/metrics por época
- Salva CP_epochX.pth e CP_best.pth (menor val loss)
"""

import os
import sys
import argparse
from glob import glob

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

# --- garantir que o diretório do projeto está no sys.path ---
ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from config import SCALE, N_CLASSES, PATCH_SIZE, CHECKPOINTS_DIR, get_device
from utils.data_loading import BasicDataset
from unet import UNet


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Dataloaders (train + val)
# -----------------------------
def build_dataloaders(
    data_dir="data",
    val_dir="data/val",
    batch_size=4,
    num_workers=2
):
    train_imgs = os.path.join(data_dir, "imgs")
    train_masks = os.path.join(data_dir, "masks_idx")

    if not (os.path.isdir(train_imgs) and os.path.isdir(train_masks)):
        raise FileNotFoundError(
            f"Pastas de treino não encontradas:\n- {train_imgs}\n- {train_masks}\n"
            "Verifique se você gerou/copiou os dados corretamente."
        )

    train_set = BasicDataset(train_imgs, train_masks, scale=SCALE, patch_size=PATCH_SIZE)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    # Val opcional
    val_loader = None
    val_imgs = os.path.join(val_dir, "imgs")
    val_masks = os.path.join(val_dir, "masks_idx")
    if os.path.isdir(val_imgs) and os.path.isdir(val_masks):
        has_val = len(glob(os.path.join(val_imgs, "*"))) > 0 and \
                  len(glob(os.path.join(val_masks, "*"))) > 0
        if has_val:
            val_set = BasicDataset(val_imgs, val_masks, scale=SCALE, patch_size=PATCH_SIZE)
            val_loader = DataLoader(
                val_set,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0
            )

    return train_loader, val_loader


# -----------------------------
# Avaliação (val) por época
# -----------------------------
@torch.no_grad()
def evaluate(model, loader, criterion, device, amp=False):
    if loader is None:
        return None, None

    model.eval()
    running = 0.0
    n = 0
    accs = []

    for batch in loader:
        imgs = batch['image'].to(device=device, dtype=torch.float32, non_blocking=True)
        true_masks = batch['mask'].to(device=device, dtype=torch.long)

        with autocast(device_type=device.type, enabled=(amp and device.type == 'cuda')):
            masks_pred = model(imgs)
            loss = criterion(masks_pred, true_masks)

        bs = imgs.size(0)
        running += loss.item() * bs
        n += bs

        accs.append(accuracy_multiclass(masks_pred, true_masks))

    model.train()
    val_loss = running / max(1, n)
    val_acc = sum(accs) / len(accs) if accs else None
    return val_loss, val_acc


def accuracy_multiclass(pred, target):
    pred = torch.argmax(pred, dim=1)  # [B,H,W]
    correct = (pred == target).float().sum()
    total = torch.numel(target)
    return (correct / total).item()


def prune_old_checkpoints(epoch: int, keep_last: int):
    """Mantém só os últimos `keep_last` checkpoints de época (CP_best.pth nunca é removido)."""
    if keep_last <= 0:
        return
    old_epoch = epoch - keep_last
    if old_epoch >= 1:
        old_path = CHECKPOINTS_DIR / f"CP_epoch{old_epoch}.pth"
        if old_path.exists():
            old_path.unlink()


# -----------------------------
# Loop de treino
# -----------------------------
def train(args):
    set_seed(args.seed)

    device = get_device(force_cpu=args.cpu)
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    # Modelo
    model = UNet(n_channels=3, n_classes=N_CLASSES, bilinear=args.bilinear)
    model.to(device)

    # Dados
    train_loader, val_loader = build_dataloaders(
        data_dir=args.data_dir,
        val_dir=args.val_dir,
        batch_size=args.batch_size,
        num_workers=args.workers
    )
    print(f"[INFO] Train samples: {len(train_loader.dataset)}")
    print(f"[INFO] Val samples:   {len(val_loader.dataset) if val_loader is not None else 0}")

    # Otimizador / Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    # AMP
    scaler = GradScaler(device=device.type, enabled=args.amp and device.type == 'cuda')

    # Optionally load checkpoint
    if args.load and os.path.isfile(args.load):
        print(f"[INFO] Loading weights from {args.load}")
        state = torch.load(args.load, map_location=device)

        model_dict = model.state_dict()

        # carrega só o que tem shape compatível
        state = {k: v for k, v in state.items()
                 if k in model_dict and v.shape == model_dict[k].shape}

        model_dict.update(state)
        model.load_state_dict(model_dict)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    best_val = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}', leave=False)
        for batch in pbar:
            imgs = batch['image'].to(device=device, dtype=torch.float32, non_blocking=True)
            true_masks = batch['mask'].to(device=device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=device.type, enabled=scaler.is_enabled()):
                masks_pred = model(imgs)
                loss = criterion(masks_pred, true_masks)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            acc = accuracy_multiclass(masks_pred, true_masks)
            bs = imgs.size(0)
            epoch_acc += acc * bs
            epoch_loss += loss.item() * bs
            seen += bs
            pbar.set_postfix(loss=epoch_loss / max(1, seen), acc=epoch_acc / max(1, seen))

        train_epoch_loss = epoch_loss / max(1, seen)
        train_epoch_acc = epoch_acc / max(1, seen)

        # Validação
        val_msg = ""
        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, amp=args.amp)
            val_msg = f"  val_loss={val_loss:.4f} acc={val_acc:.4f}"
            # Melhor modelo (menor val loss)
            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), CHECKPOINTS_DIR / 'CP_best.pth')

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_epoch_loss:.4f} "
            f"train_acc={train_epoch_acc:.4f}"
            f"{val_msg}"
        )

        torch.save(model.state_dict(), CHECKPOINTS_DIR / f'CP_epoch{epoch}.pth')
        prune_old_checkpoints(epoch, args.keep_last)

    print("[INFO] Treino finalizado.")
    if val_loader is not None:
        print(f"[INFO] Melhor val_loss: {best_val:.6f} (modelo salvo em {CHECKPOINTS_DIR / 'CP_best.pth'})")


# -----------------------------
# Main / Argparse
# -----------------------------
def get_args():
    p = argparse.ArgumentParser(description="Treino U-Net com validação opcional")
    p.add_argument('--data-dir', type=str, default='data', help='pasta com data/imgs e data/masks')
    p.add_argument('--val-dir', type=str, default='data/val', help='pasta com val/imgs e val/masks (opcional)')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--bilinear', action='store_true', help='usar upsampling bilinear (default: transposed conv)')
    p.add_argument('--amp', action='store_true', help='mixed precision (se GPU suportar)')
    p.add_argument('--cpu', action='store_true', help='forçar CPU')
    p.add_argument('--load', type=str, default='', help='caminho para checkpoint .pth (opcional)')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--seed', type=int, default=42, help='seed para reprodutibilidade')
    p.add_argument('--keep-last', type=int, default=5,
                    help='quantos checkpoints de época recentes manter em disco (0 = manter todos)')
    return p.parse_args()


if __name__ == '__main__':
    args = get_args()
    train(args)
