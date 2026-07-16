
# -*- coding: utf-8 -*-
"""
Análise comparativa dos treinos com diferentes funções de ativação.

Lê todos os results/run_*.json gerados pelo train.py e produz:
- uma tabela-resumo no terminal;
- results/comparison_summary.csv (mesma tabela, para planilha/relatório);
- results/comparison.png com gráficos comparativos (loss/acc por época,
  tempo total e pico de VRAM por ativação).

Quando há mais de um run para a mesma ativação, usa o mais recente.
"""

import csv
import json
import argparse
from glob import glob

import matplotlib
matplotlib.use("Agg")  # só salva arquivo, não abre janela
import matplotlib.pyplot as plt

from config import RESULTS_DIR


def load_runs():
    """Carrega os JSONs, mantendo o run mais recente por ativação."""
    files = sorted(glob(str(RESULTS_DIR / "run_*.json")))
    runs = {}
    for path in files:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # 'files' já vem ordenado por nome (que inclui timestamp), então o
        # último a sobrescrever cada ativação é naturalmente o mais recente.
        runs[data["activation"]] = data
    return list(runs.values())


def print_summary(runs):
    cols = [
        ("activation", "Ativação"),
        ("best_val_loss", "Best val_loss"),
        ("final_val_acc", "Val acc final"),
        ("final_train_acc", "Train acc final"),
        ("total_time_sec", "Tempo (s)"),
        ("gpu_peak_mb", "VRAM pico (MB)"),
        ("tracemalloc_peak_mb", "Python pico (MB)"),
    ]
    header = " | ".join(f"{label:>16}" for _, label in cols)
    print(header)
    print("-" * len(header))
    for r in runs:
        cells = []
        for key, _ in cols:
            v = r.get(key)
            if isinstance(v, float):
                cells.append(f"{v:>16.4f}")
            else:
                cells.append(f"{str(v):>16}")
        print(" | ".join(cells))


def save_csv(runs):
    keys = [
        "activation", "best_val_loss", "final_val_acc", "final_train_acc",
        "final_train_loss", "total_time_sec", "avg_epoch_time_sec",
        "gpu_peak_mb", "tracemalloc_peak_mb", "epochs", "batch_size",
        "learning_rate", "device",
    ]
    out = RESULTS_DIR / "comparison_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in runs:
            writer.writerow(r)
    print(f"[INFO] Tabela salva em: {out}")


def plot(runs):
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    # (1) val_loss por época
    ax = axs[0, 0]
    for r in runs:
        epochs = [h["epoch"] for h in r["history"] if h["val_loss"] is not None]
        vals = [h["val_loss"] for h in r["history"] if h["val_loss"] is not None]
        if vals:
            ax.plot(epochs, vals, marker="o", label=r["activation"])
    ax.set_title("Val loss por época")
    ax.set_xlabel("Época")
    ax.set_ylabel("val_loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (2) train_acc por época
    ax = axs[0, 1]
    for r in runs:
        epochs = [h["epoch"] for h in r["history"]]
        accs = [h["train_acc"] for h in r["history"]]
        ax.plot(epochs, accs, marker="o", label=r["activation"])
    ax.set_title("Train accuracy por época")
    ax.set_xlabel("Época")
    ax.set_ylabel("train_acc")
    ax.legend()
    ax.grid(True, alpha=0.3)

    names = [r["activation"] for r in runs]

    # (3) tempo total
    ax = axs[1, 0]
    ax.bar(names, [r["total_time_sec"] for r in runs])
    ax.set_title("Tempo total de treino")
    ax.set_ylabel("segundos")
    ax.tick_params(axis="x", rotation=30)

    # (4) pico de VRAM
    ax = axs[1, 1]
    gpu = [(r.get("gpu_peak_mb") or 0) for r in runs]
    ax.bar(names, gpu, color="tab:orange")
    ax.set_title("Pico de VRAM (torch.cuda)")
    ax.set_ylabel("MB")
    ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    out = RESULTS_DIR / "comparison.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[INFO] Gráficos salvos em: {out}")


def main():
    ap = argparse.ArgumentParser(description="Análise comparativa dos treinos por ativação")
    ap.add_argument("--no-plot", action="store_true", help="não gerar a figura (só tabela/CSV)")
    args = ap.parse_args()

    runs = load_runs()
    if not runs:
        print(f"Nenhum run encontrado em {RESULTS_DIR}. Rode o train.py com --activation primeiro.")
        return

    print_summary(runs)
    save_csv(runs)
    if not args.no_plot:
        plot(runs)


if __name__ == "__main__":
    main()
