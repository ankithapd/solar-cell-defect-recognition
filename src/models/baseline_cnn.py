
import torch
from torch import nn


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):

        return self.block(x)


class BaselineCNN(nn.Module):

    def __init__(
        self,
        input_channels=1,
        convolution_channels=(32, 64, 128),
        dropout=0.3
    ):

        super().__init__()

        channels = convolution_channels

        self.features = nn.Sequential(

            ConvBlock(input_channels, channels[0]),

            ConvBlock(channels[0], channels[1]),

            ConvBlock(channels[1], channels[2])
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(channels[2] * 4 * 4, 64),

            nn.ReLU(inplace=True),

            nn.Dropout(p=dropout),

            nn.Linear(64, 1)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x.squeeze(-1)
