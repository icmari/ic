"""Fábrica de funções de ativação da U-Net.

Centraliza a criação das ativações internas (entre as convoluções) para que
o modelo possa alternar entre elas por linha de comando (--activation),
permitindo comparar o efeito de cada uma no treino.

Inclui a q-sigmoide, baseada na estatística não-extensiva de Tsallis,
conforme:

    Rodrigues, P.S.; Wachs-Lopes, G.; Santos, R.M.; Coltri, E.; Giraldi, G.A.
    "A q-Extension of Sigmoid Functions and the Application for Enhancement
    of Ultrasound Images". Entropy 2019, 21(4), 430.
    https://doi.org/10.3390/e21040430

O paper define a q-exponencial (Eq. 7):

    exp_q(x) = [1 + (1-q)·x]^(1/(1-q))  se 1+(1-q)x > 0, senão 0

e prova que exp_q -> exp quando q -> 1. No paper, as q-sigmoides são usadas
como filtros de realce de contraste; aqui adaptamos o mesmo núcleo matemático
para o formato de função de ativação, trocando a exponencial da sigmoide
clássica pela q-exponencial:

    q_sigmoid(x) = 1 / (1 + exp_q(-x))

Para q = 1 recupera exatamente torch.sigmoid (sigmoide padrão). O parâmetro
q controla o formato da curva (decaimento em lei de potência em vez de
exponencial), que é o grau de liberdade extra explorado no paper.
"""

import torch
import torch.nn as nn


class QSigmoid(nn.Module):
    """q-sigmoide: 1 / (1 + exp_q(-x)), com exp_q de Tsallis (ver módulo)."""

    def __init__(self, q=1.5, eps=1e-6):
        super().__init__()
        self.q = float(q)
        self.eps = eps

    def forward(self, x):
        if abs(self.q - 1.0) < 1e-8:
            return torch.sigmoid(x)

        # calcula em float32 por estabilidade (potências com expoente
        # negativo estouram fácil em float16 sob AMP)
        x32 = x.float()
        one_minus_q = 1.0 - self.q

        # exp_q(-x) = [1 + (1-q)(-x)]^(1/(1-q)), com a condição de corte do
        # paper (base <= 0) tratada pelo clamp: para q < 1 a base clampada
        # leva exp_q ~ 0 (saída satura em 1); para q > 1 leva exp_q -> +inf
        # (saída satura em 0) — a extensão contínua correta em ambos os casos.
        base = torch.clamp(1.0 + one_minus_q * (-x32), min=self.eps)
        exp_q = base ** (1.0 / one_minus_q)

        out = 1.0 / (1.0 + exp_q)
        return out.to(x.dtype)

    def extra_repr(self):
        return f"q={self.q}"


_ACTIVATIONS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "leaky_relu": lambda: nn.LeakyReLU(negative_slope=0.1, inplace=True),
    "elu": lambda: nn.ELU(inplace=True),
    "gelu": lambda: nn.GELU(),
    "tanh": lambda: nn.Tanh(),
    "sigmoid": lambda: nn.Sigmoid(),
    "q_sigmoid": lambda: QSigmoid(q=1.5),
}


def available_activations():
    """Nomes suportados. Além destes, aceita 'q_sigmoid:<q>' (ex: q_sigmoid:0.5)."""
    return sorted(_ACTIVATIONS.keys())


def get_activation(name):
    """Devolve uma instância nova do módulo de ativação pelo nome.

    Aceita também o formato paramétrico 'q_sigmoid:<q>' para escolher o
    valor do índice entrópico q (ex: 'q_sigmoid:0.5', 'q_sigmoid:2.0').
    """
    key = str(name).lower()
    if key in _ACTIVATIONS:
        return _ACTIVATIONS[key]()
    if key.startswith("q_sigmoid:"):
        try:
            q = float(key.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"Valor de q inválido em '{name}' (ex. válido: q_sigmoid:0.5)")
        return QSigmoid(q=q)
    raise ValueError(
        f"Ativação '{name}' desconhecida. Opções: {available_activations()} "
        "ou 'q_sigmoid:<q>'"
    )
