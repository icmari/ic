
# -*- coding: utf-8 -*-
"""
Mostra a imagem de entrada com os contornos previstos pela U-Net sobrepostos
(Original | separador | Contornos). Abre uma janela OpenCV e salva o
resultado como "output_overlay.png". Fecha com ESC ou ao clicar no X da janela.
"""

import argparse

import numpy as np
import torch
import cv2

from config import get_device
from inference import load_image_rgb, load_model, predict_logits, draw_contours


def main():
    ap = argparse.ArgumentParser(description="Predição U-Net com exibição visual.")
    ap.add_argument("--model", type=str, default="checkpoints/CP_best.pth", help="caminho do modelo treinado")
    ap.add_argument("--image", type=str, required=True, help="imagem de entrada")
    ap.add_argument("--threshold", type=float, default=0.5, help="limiar (0-1) para binarização")
    ap.add_argument("--amp", action="store_true", help="usar mixed precision (GPU)")
    ap.add_argument("--cpu", action="store_true", help="forçar CPU")
    ap.add_argument("--save", type=str, default="output_overlay.png", help="caminho de saída do overlay")
    args = ap.parse_args()

    device = get_device(force_cpu=args.cpu)
    print(f"[INFO] Device: {device}")

    net = load_model(args.model, n_classes=1, device=device)
    print(f"[INFO] Modelo carregado: {args.model}")

    arr, img_pil, (W, H) = load_image_rgb(args.image)
    x = torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=torch.float32)

    logits = predict_logits(net, x, resize_to=(H, W), amp=args.amp)
    probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
    mask01 = (probs > args.threshold).astype(np.uint8)

    bgr_pred, contours = draw_contours(img_pil, mask01)
    print(f"[RESULT] contornos={len(contours)}, threshold={args.threshold}")

    original_bgr = np.array(img_pil)[:, :, ::-1]
    sep = np.full((H, 10, 3), 255, dtype=np.uint8)
    combined = np.concatenate([original_bgr, sep, bgr_pred], axis=1)

    cv2.imwrite(args.save, bgr_pred)
    print(f"[INFO] Imagem salva como: {args.save}")

    win = "U-Net Prediction (Original | Contornos)"
    cv2.imshow(win, combined)
    print("[INFO] Pressione ESC para fechar ou feche a janela no X.")
    while True:
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if cv2.waitKey(20) & 0xFF == 27:  # ESC
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
