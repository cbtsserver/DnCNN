"""
DnCNN architecture (residual learning image denoiser).
Reference: Zhang et al., "Beyond a Gaussian Denoiser: Residual Learning of
Deep CNN for Image Denoising", 2017.

The network predicts the NOISE present in the image, and the clean image
is recovered as: clean = noisy - predicted_noise.
"""

import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(self, channels=3, num_layers=17, features=64):
        super(DnCNN, self).__init__()

        layers = [
            nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]

        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(features, channels, kernel_size=3, padding=1, bias=False))

        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        predicted_noise = self.dncnn(x)
        return x - predicted_noise
