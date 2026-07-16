"""Lógica de inferência compartilhada pelos scripts predict_*.py.

Antes, cada predict_*.py reimplementava sua própria versão de
carregar imagem, carregar modelo e rodar o forward pass. Este módulo
concentra essa lógica para evitar duplicação e divergência entre os scripts.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import N_CLASSES, get_device
from unet import UNet


def load_image_rgb(path):
    """Carrega uma imagem como RGB. Retorna (array float32 [3,H,W] em 0..1, imagem PIL, (W,H))."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return arr, img, (w, h)


def load_model(checkpoint_path, n_classes=N_CLASSES, device=None):
    """Instancia a UNet e carrega os pesos de um checkpoint .pth."""
    device = device or get_device()
    net = UNet(n_channels=3, n_classes=n_classes)
    state = torch.load(checkpoint_path, map_location="cpu")
    net.load_state_dict(state)
    return net.to(device).eval()


def predict_logits(model, x, resize_to=None, amp=False):
    """Roda o forward em modo eval/no_grad.

    resize_to: (H, W) opcional para reamostrar os logits de volta ao
    tamanho original da imagem (caso a entrada tenha sido reescalada).
    """
    device = next(model.parameters()).device
    with torch.no_grad():
        if amp and device.type == "cuda":
            from torch.amp import autocast
            with autocast(device_type="cuda", enabled=True):
                logits = model(x)
        else:
            logits = model(x)
    if resize_to is not None:
        logits = F.interpolate(logits, size=resize_to, mode="bilinear", align_corners=False)
    return logits


def mask_binary(logits, threshold=0.5):
    """Logits [1,1,H,W] -> máscara np.uint8 [H,W] com valores 0/1."""
    probs = torch.sigmoid(logits)
    mask = (probs > threshold).to(torch.uint8)
    return mask.squeeze(0).squeeze(0).cpu().numpy()


def mask_multiclass(logits):
    """Logits [1,C,H,W] -> máscara np.uint8 [H,W] com índice de classe (argmax)."""
    pred = torch.argmax(logits, dim=1)
    return pred.squeeze(0).cpu().to(torch.uint8).numpy()


def draw_contours(img_pil, mask01):
    """Desenha contornos verdes de uma máscara binária sobre a imagem.

    Retorna (imagem BGR pronta pro OpenCV, lista de contornos).
    """
    import cv2

    base = np.array(img_pil, dtype=np.uint8)[:, :, ::-1].copy()  # RGB -> BGR
    m = (mask01.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(base, contours, -1, (0, 255, 0), 2)
    return base, contours
