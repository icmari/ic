# -*- coding: utf-8 -*-
"""
Inferência com U-Net treinada (segmentação multiclasse)
Suporte a imagens .tiff (8 ou 16 bits)
"""

import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

from config import N_CLASSES, SCALE, CLASS_PLOT_COLORS, CHECKPOINTS_DIR, get_device
from inference import load_model, predict_logits, mask_multiclass


def main():
    ap = argparse.ArgumentParser(description="Inferência multiclasse em TIFF")
    ap.add_argument("--model", type=str, default=str(CHECKPOINTS_DIR / "CP_epoch20.pth"))
    ap.add_argument("--image", type=str, default="data/imgs/raster01.tif")
    ap.add_argument("--scale", type=float, default=SCALE)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = get_device(force_cpu=args.cpu)

    model = load_model(args.model, n_classes=N_CLASSES, device=device)

    print("[INFO] Carregando TIFF...")
    img_pil = Image.open(args.image)
    if img_pil.mode != "RGB":
        img_pil = img_pil.convert("RGB")

    w, h = img_pil.size
    img_pil = img_pil.resize((int(w * args.scale), int(h * args.scale)))

    img = np.array(img_pil).astype(np.float32)
    img = img / img.max()  # normalização dinâmica (funciona p/ 8 ou 16 bits)
    img = img.transpose((2, 0, 1))
    x = torch.from_numpy(img).float().unsqueeze(0).to(device)

    logits = predict_logits(model, x)
    mask = mask_multiclass(logits)

    cmap = ListedColormap(CLASS_PLOT_COLORS)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title("Imagem TIFF")
    plt.imshow(img_pil)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Máscara predita")
    plt.imshow(mask, cmap=cmap, vmin=0, vmax=N_CLASSES - 1)
    plt.colorbar(ticks=range(N_CLASSES))
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 6))
    plt.imshow(img_pil)
    plt.imshow(mask, cmap=cmap, alpha=0.5, vmin=0, vmax=N_CLASSES - 1)
    plt.axis("off")
    plt.show()

    print("[INFO] Inferência concluída.")


if __name__ == "__main__":
    main()
