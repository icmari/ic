
# -*- coding: utf-8 -*-
"""
Predição com U-Net
- Aceita arquivo único ou diretório (--input)
- Suporta n_classes=1 (binário) e n_classes>1 (multiclasse)
- Salva máscaras em --output, mantendo o nome-base dos arquivos
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import N_CLASSES, get_device
from inference import load_image_rgb, load_model, predict_logits, mask_binary, mask_multiclass


def list_images(maybe_dir_or_file):
    p = Path(maybe_dir_or_file)
    if p.is_dir():
        files = []
        for ext in ('*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp'):
            files.extend(sorted(p.glob(ext)))
        return [str(f) for f in files]
    elif p.is_file():
        return [str(p)]
    else:
        raise FileNotFoundError(f'Entrada não encontrada: {maybe_dir_or_file}')


def main():
    ap = argparse.ArgumentParser(description='Predição com U-Net')
    ap.add_argument('--model', type=str, required=True, help='caminho do checkpoint .pth')
    ap.add_argument('--input', type=str, required=True, help='arquivo de imagem ou diretório de imagens')
    ap.add_argument('--output', type=str, default='outputs', help='pasta de saída')
    ap.add_argument('--classes', type=int, default=N_CLASSES, help='número de classes da U-Net (1 = binário)')
    ap.add_argument('--scale', type=float, default=1.0, help='escala opcional (ex.: 0.5 reduz pela metade)')
    ap.add_argument('--mask-threshold', type=float, default=0.5, help='limiar p/ binarização quando classes=1')
    ap.add_argument('--amp', action='store_true', help='usar mixed precision se GPU disponível')
    ap.add_argument('--cpu', action='store_true', help='forçar CPU')
    args = ap.parse_args()

    device = get_device(force_cpu=args.cpu)
    print(f'INFO: Using device {device}')

    net = load_model(args.model, n_classes=args.classes, device=device)
    print('INFO: Model loaded!')

    img_paths = list_images(args.input)
    if not img_paths:
        print('WARN: Nenhuma imagem encontrada no input.')
        return

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, img_path in enumerate(img_paths, 1):
        try:
            img_arr, img_pil, (orig_w, orig_h) = load_image_rgb(img_path)

            if args.scale != 1.0:
                new_w = int(round(orig_w * args.scale))
                new_h = int(round(orig_h * args.scale))
                img_arr = np.transpose(
                    np.asarray(img_pil.resize((new_w, new_h), Image.BICUBIC), dtype=np.float32) / 255.0,
                    (2, 0, 1)
                )

            x = torch.from_numpy(img_arr).unsqueeze(0).to(device=device, dtype=torch.float32)
            logits = predict_logits(net, x, amp=args.amp)

            out_name = Path(img_path).stem + '.png'
            out_path = str(out_dir / out_name)

            if args.classes == 1:
                mask = mask_binary(logits, threshold=args.mask_threshold) * 255
            else:
                mask = mask_multiclass(logits)
            Image.fromarray(mask.astype(np.uint8)).save(out_path)

            if i % 20 == 0 or i == len(img_paths):
                print(f'INFO: {i}/{len(img_paths)} imagens processadas')

        except Exception as e:
            print(f'ERRO ao processar {img_path}: {e}')

    print(f'Concluído. Máscaras salvas em: {out_dir.resolve()}')


if __name__ == '__main__':
    main()
