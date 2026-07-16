"""Configuração central do projeto.

Antes, constantes como SCALE, N_CLASSES e o mapa de cores das classes
estavam duplicadas (e às vezes inconsistentes) em vários scripts
(train.py, predict_daunet.py, pixelacc.py, preprocessamento.py...).
Este módulo é a única fonte de verdade para esses valores.
"""

from pathlib import Path

import torch

# --- Hiperparâmetros / dados ---
SCALE = 0.25
N_CLASSES = 8
PATCH_SIZE = 256

# --- Caminhos (relativos à raiz do projeto) ---
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
IMG_DIR = DATA_DIR / "imgs"
MASK_DIR = DATA_DIR / "masks"
MASK_IDX_DIR = DATA_DIR / "masks_idx"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
DEFAULT_CHECKPOINT = CHECKPOINTS_DIR / "CP_best.pth"
RESULTS_DIR = ROOT_DIR / "results"

# --- Classes de cobertura do solo ---
# RGB (0-255) da máscara anotada -> índice de classe usado pelo modelo.
COLOR_MAP = {
    (255, 0, 0): 0,        # Urbano
    (38, 115, 0): 1,       # Vegetação Densa
    (0, 0, 0): 2,          # Sombra
    (255, 255, 0): 3,      # Vegetação Esparsa
    (133, 199, 126): 4,    # Agricultura
    (128, 128, 128): 5,    # Rocha
    (139, 69, 19): 6,      # Solo Exposto
    (84, 117, 168): 7,     # Água
}

CLASS_NAMES = [
    "Urbano", "Vegetação Densa", "Sombra", "Vegetação Esparsa",
    "Agricultura", "Rocha", "Solo Exposto", "Água",
]

# Cores (0..1) usadas nos plots de overlay/matplotlib, na mesma ordem das classes.
CLASS_PLOT_COLORS = [
    (1.0, 0.0, 0.0),
    (0.0, 0.45, 0.0),
    (0.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (0.5, 0.8, 0.5),
    (0.7, 0.7, 0.7),
    (0.6, 0.3, 0.1),
    (0.0, 0.0, 1.0),
]


def get_device(force_cpu: bool = False) -> torch.device:
    return torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
