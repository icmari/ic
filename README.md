# U-Net — Segmentação de Cobertura do Solo

Segmentação semântica (8 classes) usando U-Net (PyTorch), a partir de imagens
raster (`.tif`/`.png`).

## Classes

| Índice | Classe |
|---|---|
| 0 | Urbano |
| 1 | Vegetação Densa |
| 2 | Sombra |
| 3 | Vegetação Esparsa |
| 4 | Agricultura |
| 5 | Rocha |
| 6 | Solo Exposto |
| 7 | Água |

Ver `config.py` para o mapa RGB → classe.

## Setup do ambiente

O `.venv/` não é versionado (é específico de cada máquina). Para configurar
do zero após clonar o repositório:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Só se você tiver GPU NVIDIA (senão pule e vá direto pro pip install -r):
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

## Dados e checkpoints

`data/` e `checkpoints/` também não são versionados (pesados demais para o
GitHub — um checkpoint sozinho já passa do limite de 100 MB por arquivo).
Eles precisam ser copiados manualmente (Drive, pen drive, etc.) para dentro
da pasta do projeto, respeitando esta estrutura:

```
U-Net/
├── data/
│   ├── imgs/          # imagens de entrada
│   ├── masks/         # máscaras RGB anotadas
│   └── masks_idx/      # máscaras indexadas (geradas por preprocessamento.py)
└── checkpoints/
    └── CP_best.pth    # modelo treinado
```

Alternativamente, os scripts de treino e predição aceitam qualquer caminho
via linha de comando (`--data-dir`, `--model`, `--image`, `--input`), então
os arquivos podem ficar em qualquer pasta, desde que apontados corretamente.

## Uso

**Prever uma imagem (com visualização):**
```powershell
python predict_single_show.py --model checkpoints/CP_best.pth --image data/imgs/021.png --threshold 0.5 --amp
```

**Prever em lote (arquivo ou diretório de imagens):**
```powershell
python predict.py --model checkpoints/CP_best.pth --input data/imgs --output outputs --classes 8
```

**Treinar:**
```powershell
python train.py --epochs 40 --batch-size 4 --learning-rate 1e-4 --amp
```

**Pré-processar máscaras RGB em índices de classe:**
```powershell
python preprocessamento.py
```

Ver `TUTORIAL-IMPLEMENTACAO-U-NET.docx` para o passo a passo detalhado
original.
