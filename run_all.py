import argparse
from pathlib import Path

from config import IMG_DIR, CHECKPOINTS_DIR
from predict_single_matplotlib import predict_and_plot


def main():
    ap = argparse.ArgumentParser(description="Roda predict_single_matplotlib em lote sobre data/imgs")
    ap.add_argument("--model", type=str, default=str(CHECKPOINTS_DIR / "CP_best.pth"))
    ap.add_argument("--count", type=int, default=90, help="quantidade de imagens 000.png..NNN.png")
    ap.add_argument("--out-dir", type=str, default="outputs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        img_path = IMG_DIR / f"{i:03}.png"
        out_path = out_dir / f"{i:03}.png"

        if not img_path.exists():
            print(f"AVISO: {img_path} não existe, pulando.")
            continue

        print(f"Processando {img_path} -> {out_path}")
        predict_and_plot(model_path=args.model, image_path=str(img_path), save_path=str(out_path))


if __name__ == "__main__":
    main()
