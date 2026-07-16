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
    


class BasicDataset(Dataset):
    def __init__(self, images_dir, mask_dir, scale=1.0, patch_size=256):
        self.images_dir = Path(images_dir)
        self.mask_dir = Path(mask_dir)
        self.scale = scale
        self.patch_size = patch_size

        self.ids = [
            splitext(f)[0]
            for f in listdir(images_dir)
            if isfile(join(images_dir, f)) and not f.startswith('.')
        ]

        if not self.ids:
            raise RuntimeError("Nenhuma imagem encontrada")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]

        img_file = list(self.images_dir.glob(name + '.*'))
        mask_file = list(self.mask_dir.glob(name + '.*'))

        img = Image.open(img_file[0]).convert("RGB")
        mask = Image.open(mask_file[0])  # já indexada

        if self.scale != 1.0:
            w, h = img.size
            img = img.resize((int(w*self.scale), int(h*self.scale)), Image.BICUBIC)
            mask = mask.resize((int(w*self.scale), int(h*self.scale)), Image.NEAREST)

        img = np.array(img).transpose((2, 0, 1)) / 255.0
        mask = np.array(mask, dtype=np.int64)

        c, h, w = img.shape

        if h >= self.patch_size and w >= self.patch_size:
            x = np.random.randint(0, w - self.patch_size + 1)
            y = np.random.randint(0, h - self.patch_size + 1)
            img = img[:, y:y + self.patch_size, x:x + self.patch_size]
            mask = mask[y:y + self.patch_size, x:x + self.patch_size]

        return {
            "image": torch.from_numpy(img).float().contiguous(),
            "mask": torch.from_numpy(mask).long().contiguous()
        }

