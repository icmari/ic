import os
import numpy as np
from PIL import Image

from config import IMG_DIR

def convert_folder_tif_to_png(input_dir, output_dir=None):
    """
    Converte todos os .tif de uma pasta para .png
    Normaliza para 8 bits (ideal para LaTeX / Overleaf)
    """
    if output_dir is None:
        output_dir = input_dir

    os.makedirs(output_dir, exist_ok=True)

    for file in os.listdir(input_dir):
        if file.lower().endswith(".tif") or file.lower().endswith(".tiff"):
            input_path = os.path.join(input_dir, file)
            output_name = os.path.splitext(file)[0] + ".png"
            output_path = os.path.join(output_dir, output_name)

            img = np.array(Image.open(input_path))

            # Normalização para 8 bits
            if img.dtype != np.uint8:
                img = img.astype(np.float32)
                img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                img = (img * 255).astype(np.uint8)

            Image.fromarray(img).save(output_path)

            print(f"Convertido: {file} -> {output_name}")

# -------------------------
# APLICAÇÃO NAS SUAS PASTAS
# -------------------------

# Imagens originais
convert_folder_tif_to_png(str(IMG_DIR))

# Predições da U-Net
convert_folder_tif_to_png("predictions/overlay")
