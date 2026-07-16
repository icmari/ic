
# -*- coding: utf-8 -*-
"""
Treino U-Net com validação.
- Lê data/imgs & data/masks_idx
- Se existir data/val/imgs & data/val/masks_idx, usa como validação explícita.
  Senão, separa automaticamente uma fração dos dados rotulados (--val-fraction).
- Salva CP_epochX.pth e CP_best.pth (menor val loss)
"""

import os
import sys
import time
import json
import argparse
import tracemalloc
from glob import glob
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

# --- garantir que o diretório do projeto está no sys.path ---
ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from config import SCALE, N_CLASSES, PATCH_SIZE, CHECKPOINTS_DIR, RESULTS_DIR, get_device
from utils.data_loading import BasicDataset, split_ids
from utils.dice_score import dice_loss
from unet import UNet
from unet.activations import available_activations


def set_seed(seed: int):
    import random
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
    num_workers=2,
    val_fraction=0.15,
    seed=42,
):
    train_imgs = os.path.join(data_dir, "imgs")
    train_masks = os.path.join(data_dir, "masks_idx")

    if not (os.path.isdir(train_imgs) and os.path.isdir(train_masks)):
        raise FileNotFoundError(
            f"Pastas de treino não encontradas:\n- {train_imgs}\n- {train_masks}\n"
            "Verifique se você gerou/copiou os dados corretamente."
        )

    val_imgs = os.path.join(val_dir, "imgs")
    val_masks = os.path.join(val_dir, "masks_idx")
    has_external_val = (
        os.path.isdir(val_imgs) and os.path.isdir(val_masks)
        and len(glob(os.path.join(val_imgs, "*"))) > 0
        and len(glob(os.path.join(val_masks, "*"))) > 0
    )

    if has_external_val:
        train_set = BasicDataset(train_imgs, train_masks, scale=SCALE, patch_size=PATCH_SIZE, augment=True)
        val_set = BasicDataset(val_imgs, val_masks, scale=SCALE, patch_size=PATCH_SIZE, augment=False)
    else:
        train_ids, val_ids = split_ids(train_masks, val_fraction=val_fraction, seed=seed)
        train_set = BasicDataset(
            train_imgs, train_masks, scale=SCALE, patch_size=PATCH_SIZE, ids=train_ids, augment=True
        )
        val_set = None
        if val_ids:
            val_set = BasicDataset(
                train_imgs, train_masks, scale=SCALE, patch_size=PATCH_SIZE, ids=val_ids, augment=False
            )
        print(
            f"[INFO] Sem data/val explícito — split automático (seed={seed}): "
            f"{len(train_ids)} treino / {len(val_ids)} validação"
        )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    val_loader = None
    if val_set is not None:
        val_loader = DataLoader(
            val_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0
        )

    return train_loader, val_loader


def compute_class_weights(ids, mask_dir, n_classes):
    """Pesos de classe (inverso da frequência, normalizado p/ média 1) a
    partir da distribuição real de pixels nas máscaras de treino."""
    counts = np.zeros(n_classes, dtype=np.int64)
    for name in ids:
        mask_file = sorted(mask_dir.glob(name + '.*'))
        m = np.array(Image.open(mask_file[0]))
        counts += np.bincount(m.flatten(), minlength=n_classes)[:n_classes]

    freq = counts / counts.sum()
    weights = 1.0 / (freq + 1e-6)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def combined_loss(masks_pred, true_masks, criterion, n_classes):
    """CrossEntropy (com pesos de classe) + Dice loss.

    Dice ajuda especialmente em classes minoritárias e é o padrão em
    tarefas de segmentação; CrossEntropy sozinha tende a ser dominada
    pelas classes mais frequentes.
    """
    loss_ce = criterion(masks_pred, true_masks)
    probs = F.softmax(masks_pred, dim=1).float()
    target_onehot = F.one_hot(true_masks, n_classes).permute(0, 3, 1, 2).float()
    loss_dice = dice_loss(probs, target_onehot, multiclass=True)
    return loss_ce + loss_dice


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
            loss = combined_loss(masks_pred, true_masks, criterion, N_CLASSES)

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
    print(f"[INFO] Ativação interna: {args.activation}")
    model = UNet(n_channels=3, n_classes=N_CLASSES, bilinear=args.bilinear, activation=args.activation)
    model.to(device)

    # Dados
    train_loader, val_loader = build_dataloaders(
        data_dir=args.data_dir,
        val_dir=args.val_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(f"[INFO] Train samples: {len(train_loader.dataset)}")
    print(f"[INFO] Val samples:   {len(val_loader.dataset) if val_loader is not None else 0}")

    # Pesos de classe (a partir da distribuição real do split de treino)
    print("[INFO] Calculando pesos de classe...")
    class_weights = compute_class_weights(
        train_loader.dataset.ids, train_loader.dataset.mask_dir, N_CLASSES
    ).to(device)
    print(f"[INFO] Pesos de classe: {class_weights.cpu().numpy().round(3).tolist()}")

    # Otimizador / Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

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

    # --- Instrumentação de recursos ---
    # tracemalloc mede as alocações do heap do PYTHON (estruturas Python).
    # O grosso da memória (tensores) fica na VRAM/heap do C++ do torch, que o
    # tracemalloc NÃO enxerga — por isso medimos a VRAM separadamente com
    # torch.cuda.max_memory_allocated(). Os dois números são complementares.
    tracemalloc.start()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    history = []
    best_val = float('inf')
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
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
                loss = combined_loss(masks_pred, true_masks, criterion, N_CLASSES)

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
        val_loss, val_acc = None, None
        val_msg = ""
        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, amp=args.amp)
            scheduler.step(val_loss)
            val_msg = f"  val_loss={val_loss:.4f} acc={val_acc:.4f} lr={optimizer.param_groups[0]['lr']:.2e}"
            # Melhor modelo (menor val loss)
            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), CHECKPOINTS_DIR / 'CP_best.pth')

        epoch_time = time.perf_counter() - t_epoch
        print(
            f"Epoch {epoch}: "
            f"train_loss={train_epoch_loss:.4f} "
            f"train_acc={train_epoch_acc:.4f}"
            f"{val_msg}"
            f"  ({epoch_time:.1f}s)"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_epoch_loss,
            "train_acc": train_epoch_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]['lr'],
            "epoch_time_sec": epoch_time,
        })

        torch.save(model.state_dict(), CHECKPOINTS_DIR / f'CP_epoch{epoch}.pth')
        prune_old_checkpoints(epoch, args.keep_last)

    # --- Fecha instrumentação e salva o resultado do run ---
    total_time = time.perf_counter() - t_start
    py_current, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gpu_peak_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else None

    results = {
        "activation": args.activation,
        "device": device.type,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset) if val_loader is not None else 0,
        "best_val_loss": best_val if val_loader is not None else None,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_train_acc": history[-1]["train_acc"] if history else None,
        "final_val_acc": history[-1]["val_acc"] if history else None,
        "total_time_sec": total_time,
        "avg_epoch_time_sec": total_time / max(1, args.epochs),
        "tracemalloc_peak_mb": py_peak / 1e6,
        "gpu_peak_mb": gpu_peak_mb,
        "history": history,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # ':' de nomes paramétricos (q_sigmoid:0.5) é inválido em arquivo no Windows
    safe_activation = args.activation.replace(":", "-")
    out_file = RESULTS_DIR / f"run_{safe_activation}_{stamp}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("[INFO] Treino finalizado.")
    print(f"[INFO] Tempo total: {total_time:.1f}s | pico Python (tracemalloc): {py_peak / 1e6:.1f} MB"
          + (f" | pico VRAM: {gpu_peak_mb:.1f} MB" if gpu_peak_mb is not None else ""))
    print(f"[INFO] Resultado salvo em: {out_file}")
    if val_loader is not None:
        print(f"[INFO] Melhor val_loss: {best_val:.6f} (modelo salvo em {CHECKPOINTS_DIR / 'CP_best.pth'})")


# -----------------------------
# Main / Argparse
# -----------------------------
def get_args():
    p = argparse.ArgumentParser(description="Treino U-Net com validação")
    p.add_argument('--data-dir', type=str, default='data', help='pasta com data/imgs e data/masks_idx')
    p.add_argument('--val-dir', type=str, default='data/val',
                    help='pasta com val/imgs e val/masks_idx (opcional; se ausente, faz split automático)')
    p.add_argument('--val-fraction', type=float, default=0.15,
                    help='fração dos dados rotulados usada como validação quando --val-dir não existe')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--activation', type=str, default='relu',
                    help=f"função de ativação interna da rede. Opções: {available_activations()} "
                         "ou 'q_sigmoid:<q>' (ex: q_sigmoid:0.5) para escolher o índice q de Tsallis")
    p.add_argument('--bilinear', action='store_true', help='usar upsampling bilinear (default: transposed conv)')
    p.add_argument('--amp', action='store_true', help='mixed precision (se GPU suportar)')
    p.add_argument('--cpu', action='store_true', help='forçar CPU')
    p.add_argument('--load', type=str, default='', help='caminho para checkpoint .pth (opcional)')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=42, help='seed para reprodutibilidade')
    p.add_argument('--keep-last', type=int, default=5,
                    help='quantos checkpoints de época recentes manter em disco (0 = manter todos)')
    return p.parse_args()


if __name__ == '__main__':
    args = get_args()
    train(args)
