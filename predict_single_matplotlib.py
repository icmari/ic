
# -*- coding: utf-8 -*-
"""
Exibe predição da U-Net com contornos via Matplotlib.
- Ideal para Jupyter/VSCode Notebook.
- Binário (n_classes=1).
- Se --save for informado, salva a figura em vez de abrir uma janela
  (necessário para uso em lote, ver run_all.py).
"""

import argparse

import numpy as np
import torch

from config import get_device
from inference import load_image_rgb, load_model, predict_logits, draw_contours


def predict_and_plot(model_path, image_path, threshold=0.5, amp=False, cpu=False, save_path=None):
    """
    Carrega modelo, roda predição binária e exibe/salva 2 painéis:
      [Imagem original | Imagem com contornos da predição]
    Retorna um dicionário com métricas leves.
    """
    import matplotlib
    if save_path:
        matplotlib.use("Agg")  # sem display, só salvar em arquivo
    import matplotlib.pyplot as plt

    device = get_device(force_cpu=cpu)
    model = load_model(model_path, n_classes=1, device=device)

    arr, img_pil, (W, H) = load_image_rgb(image_path)
    x = torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=torch.float32)

    logits = predict_logits(model, x, resize_to=(H, W), amp=amp)
    probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
    mask01 = (probs > threshold).astype(np.uint8)

    base_bgr, contours = draw_contours(img_pil, mask01)

    pos = int(mask01.sum())
    coverage = 100.0 * pos / float(H * W)
    conf_mean = float(probs[mask01 == 1].mean()) if pos > 0 else 0.0
    found = bool(pos > 0)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(np.array(img_pil))
    axs[0].set_title("Imagem")
    axs[0].axis("off")

    axs[1].imshow(base_bgr[:, :, ::-1])  # BGR -> RGB
    t = f"Pred (contornos) • found={found} • n={len(contours)} • cov={coverage:.2f}% • conf={conf_mean:.3f}"
    axs[1].set_title(t)
    axs[1].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    return {
        "encontrado": found,
        "contornos": len(contours),
        "cobertura_percent": coverage,
        "confianca_media": conf_mean,
    }


def main():
    ap = argparse.ArgumentParser(description="Predição com contornos via Matplotlib")
    ap.add_argument("--model", type=str, default="checkpoints/CP_best.pth", help="checkpoint .pth")
    ap.add_argument("--image", type=str, required=True, help="caminho da imagem")
    ap.add_argument("--threshold", type=float, default=0.5, help="limiar 0..1")
    ap.add_argument("--amp", action="store_true", help="mixed precision se GPU disponível")
    ap.add_argument("--cpu", action="store_true", help="forçar CPU")
    ap.add_argument('--save', type=str, default=None, help="Caminho para salvar a imagem de saída")
    args = ap.parse_args()

    metrics = predict_and_plot(
        model_path=args.model,
        image_path=args.image,
        threshold=args.threshold,
        amp=args.amp,
        cpu=args.cpu,
        save_path=args.save,
    )
    print(
        f"[RESULT] encontrado={metrics['encontrado']}  "
        f"contornos={metrics['contornos']}  "
        f"cobertura={metrics['cobertura_percent']:.2f}%  "
        f"confianca_media={metrics['confianca_media']:.3f}"
    )


if __name__ == "__main__":
    main()
