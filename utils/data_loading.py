import numpy as np
import torch
from PIL import Image
from os import listdir
from os.path import splitext, isfile, join
from pathlib import Path
from torch.utils.data import Dataset


def load_image(filename):
    ext = splitext(filename)[1]
    if ext == '.npy':
        return Image.fromarray(np.load(filename))
    elif ext in ['.pt', '.pth']:
        return Image.fromarray(torch.load(filename).numpy())
    else:
        return Image.open(filename)


def list_ids(mask_dir):
    """IDs (nomes sem extensão) a partir das máscaras anotadas.

    Usamos o diretório de máscaras (não o de imagens) como fonte da lista de
    IDs porque nem toda imagem em data/imgs tem anotação, e algumas imagens
    existem duplicadas em mais de um formato (ex: raster01.png e
    raster01.tif) — contar a partir das máscaras evita ambas as armadilhas.
    """
    return sorted(
        splitext(f)[0]
        for f in listdir(mask_dir)
        if isfile(join(mask_dir, f)) and not f.startswith('.')
    )


def split_ids(mask_dir, val_fraction=0.15, seed=42):
    """Separa os IDs anotados em treino/validação de forma reprodutível."""
    ids = list_ids(mask_dir)
    rng = np.random.RandomState(seed)
    shuffled = ids.copy()
    rng.shuffle(shuffled)

    n_val = max(1, int(round(len(shuffled) * val_fraction))) if len(shuffled) > 1 else 0
    val_ids = sorted(shuffled[:n_val])
    train_ids = sorted(shuffled[n_val:])
    return train_ids, val_ids


class BasicDataset(Dataset):
    def __init__(self, images_dir, mask_dir, scale=1.0, patch_size=256, ids=None, augment=False):
        self.images_dir = Path(images_dir)
        self.mask_dir = Path(mask_dir)
        self.scale = scale
        self.patch_size = patch_size
        self.augment = augment

        self.ids = list(ids) if ids is not None else list_ids(mask_dir)

        if not self.ids:
            raise RuntimeError("Nenhuma máscara encontrada")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]

        # sorted() garante escolha determinística quando a mesma imagem
        # existe em mais de um formato (ex: .png e .tif)
        img_file = sorted(self.images_dir.glob(name + '.*'))
        mask_file = sorted(self.mask_dir.glob(name + '.*'))

        img = Image.open(img_file[0]).convert("RGB")
        mask = Image.open(mask_file[0])  # já indexada

        if self.scale != 1.0:
            w, h = img.size
            img = img.resize((int(w * self.scale), int(h * self.scale)), Image.BICUBIC)
            mask = mask.resize((int(w * self.scale), int(h * self.scale)), Image.NEAREST)

        img = np.array(img).transpose((2, 0, 1)) / 255.0
        mask = np.array(mask, dtype=np.int64)

        c, h, w = img.shape

        if h >= self.patch_size and w >= self.patch_size:
            x = np.random.randint(0, w - self.patch_size + 1)
            y = np.random.randint(0, h - self.patch_size + 1)
            img = img[:, y:y + self.patch_size, x:x + self.patch_size]
            mask = mask[y:y + self.patch_size, x:x + self.patch_size]

        if self.augment:
            # imagem aérea não tem orientação fixa: flip é uma augmentação segura
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1]
                mask = mask[:, ::-1]
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :]
                mask = mask[::-1, :]

        return {
            "image": torch.from_numpy(img.copy()).float().contiguous(),
            "mask": torch.from_numpy(mask.copy()).long().contiguous()
        }
