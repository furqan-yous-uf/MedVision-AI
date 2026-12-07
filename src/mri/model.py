
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, in_channels=4, num_classes=4, base_channels=16):
        super().__init__()

        b = base_channels
        self.pool = nn.MaxPool2d(2)

        self.encoder1 = DoubleConv(in_channels, b)
        self.encoder2 = DoubleConv(b, b * 2)
        self.encoder3 = DoubleConv(b * 2, b * 4)
        self.encoder4 = DoubleConv(b * 4, b * 8)

        self.bottleneck = DoubleConv(b * 8, b * 16)

        self.upconv4 = nn.ConvTranspose2d(b * 16, b * 8, 2, 2)
        self.decoder4 = DoubleConv(b * 16, b * 8)

        self.upconv3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2)
        self.decoder3 = DoubleConv(b * 8, b * 4)

        self.upconv2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2)
        self.decoder2 = DoubleConv(b * 4, b * 2)

        self.upconv1 = nn.ConvTranspose2d(b * 2, b, 2, 2)
        self.decoder1 = DoubleConv(b * 2, b)

        self.output_layer = nn.Conv2d(b, num_classes, 1)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.decoder4(torch.cat([self.upconv4(b), e4], dim=1))
        d3 = self.decoder3(torch.cat([self.upconv3(d4), e3], dim=1))
        d2 = self.decoder2(torch.cat([self.upconv2(d3), e2], dim=1))
        d1 = self.decoder1(torch.cat([self.upconv1(d2), e1], dim=1))

        return self.output_layer(d1)
