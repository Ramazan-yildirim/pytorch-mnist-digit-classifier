"""Fully connected neural network used for MNIST classification."""

import torch
from torch import nn


class MNISTModel(nn.Module):
    """Classify a normalized 28x28 grayscale image into digits 0-9."""

    def __init__(self) -> None:
        super().__init__()
        # Attribute names are kept stable for the included state-dict checkpoint.
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(28 * 28, 128)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.output = nn.Linear(64, 10)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self.flatten(inputs)
        inputs = self.relu1(self.layer1(inputs))
        inputs = self.relu2(self.layer2(inputs))
        return self.output(inputs)
