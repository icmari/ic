""" Full assembly of the parts to form the complete network """

from .unet_parts import *
import torch.nn.functional as F


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False, activation="relu", out_activation="none"):
        """
        activation:     ativação INTERNA, usada entre as convoluções
                        (ex: relu, leaky_relu, elu, gelu, tanh, sigmoid, softsign).
        out_activation: ativação aplicada à SAÍDA da rede
                        (none, softmax, log_softmax, sigmoid). Para treino com
                        CrossEntropyLoss deve ser "none" (a loss espera logits crus).
        """
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.activation = activation
        self.out_activation = out_activation

        self.inc = DoubleConv(n_channels, 64, activation=activation)
        self.down1 = Down(64, 128, activation=activation)
        self.down2 = Down(128, 256, activation=activation)
        self.down3 = Down(256, 512, activation=activation)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor, activation=activation)
        self.up1 = Up(1024, 512 // factor, bilinear, activation=activation)
        self.up2 = Up(512, 256 // factor, bilinear, activation=activation)
        self.up3 = Up(256, 128 // factor, bilinear, activation=activation)
        self.up4 = Up(128, 64, bilinear, activation=activation)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)

        # Ativação de SAÍDA (controlável). Padrão "none" devolve logits crus.
        if self.out_activation == "softmax":
            return F.softmax(logits, dim=1)
        elif self.out_activation == "log_softmax":
            return F.log_softmax(logits, dim=1)
        elif self.out_activation == "sigmoid":
            return torch.sigmoid(logits)

        return logits
