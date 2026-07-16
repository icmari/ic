import os

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

from config import (
    N_CLASSES, SCALE, CLASS_PLOT_COLORS, CHECKPOINTS_DIR,
    IMG_DIR, MASK_IDX_DIR, get_device,
)
from inference import load_model, predict_logits

MODEL_PATH = CHECKPOINTS_DIR / "CP_epoch36.pth"
OUT_DIR = "predictions"
DEVICE = get_device()

# -------------------------
# PASTAS DE SAÍDA
# -------------------------
MASK_DIR = os.path.join(OUT_DIR, "masks_idx")
OVERLAY_DIR = os.path.join(OUT_DIR, "overlay")

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(OVERLAY_DIR, exist_ok=True)

model = load_model(MODEL_PATH, n_classes=N_CLASSES, device=DEVICE)
cmap = ListedColormap(CLASS_PLOT_COLORS)

# -------------------------
# LOOP DE INFERÊNCIA
# -------------------------
files = sorted(os.listdir(IMG_DIR))

class_pixel_count = np.zeros(N_CLASSES, dtype=np.int64)
total_pixels_dataset = 0


for file in files:
    if not file.lower().endswith((".tif", ".tiff", ".png", ".jpg")):
        continue

    print("Predizendo:", file)

    img_pil = Image.open(os.path.join(IMG_DIR, file)).convert("RGB")
    w, h = img_pil.size
    img_resized = img_pil.resize((int(w * SCALE), int(h * SCALE)))

    img = np.array(img_resized).astype(np.float32)
    img /= img.max()
    img = img.transpose((2, 0, 1))
    x = torch.from_numpy(img).unsqueeze(0).to(DEVICE)

    logits = predict_logits(model, x)
    mask = torch.argmax(logits, dim=1).squeeze().cpu().numpy()

    name, _ = os.path.splitext(file)
    gt_path = os.path.join(MASK_IDX_DIR, name + ".png")

    if not os.path.exists(gt_path):
        print("Máscara GT não encontrada para", file)
        continue

    gt_mask = Image.open(gt_path)
    gt_mask = gt_mask.resize(mask.shape[::-1], resample=Image.NEAREST)
    gt_mask = np.array(gt_mask).astype(np.uint8)

    for cls in range(N_CLASSES):
        class_pixel_count[cls] += np.sum(gt_mask == cls)
    total_pixels_dataset += gt_mask.size

    mask_out = Image.fromarray(mask.astype(np.uint8))
    mask_out.save(os.path.join(MASK_DIR, file))

    total_pixels = gt_mask.size
    correct_pixels = np.sum(mask == gt_mask)
    accuracy = correct_pixels / total_pixels * 100
    print(f"{file} — Similaridade (pixel accuracy): {accuracy:.2f}%")

    plt.figure(figsize=(6, 6))
    plt.imshow(img_resized)
    plt.imshow(mask, cmap=cmap, alpha=0.5, vmin=0, vmax=N_CLASSES - 1)
    plt.axis("off")

    overlay_path = os.path.join(OVERLAY_DIR, file)
    plt.savefig(overlay_path, bbox_inches="tight", pad_inches=0)
    plt.close()

print("\nDISTRIBUIÇÃO DE CLASSES NO DATASET:\n")
for cls in range(N_CLASSES):
    count = class_pixel_count[cls]
    percent = (count / total_pixels_dataset) * 100
    print(f"Classe {cls}: {count:,} pixels ({percent:.2f}%)")

print("Todas as predições salvas com sucesso")
