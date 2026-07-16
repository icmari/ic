import os

import numpy as np
from PIL import Image

from config import COLOR_MAP, MASK_DIR, MASK_IDX_DIR

SRC = str(MASK_DIR)         # máscaras RGB atuais
DST = str(MASK_IDX_DIR)     # NOVA pasta

os.makedirs(DST, exist_ok=True)

files = os.listdir(SRC)

for file in files:
    print("Processando:", file)
    img = Image.open(os.path.join(SRC, file)).convert("RGB")
    img = np.array(img)

    h, w, _ = img.shape
    mask = np.full((h, w), -1, dtype=np.uint8)

    for rgb, cls in COLOR_MAP.items():
        mask[(img == rgb).all(-1)] = cls

    if (mask == -1).any():
        raise ValueError(f"Cor não mapeada em {file}")

    Image.fromarray(mask).save(os.path.join(DST, file))

print("Conversão finalizada")
