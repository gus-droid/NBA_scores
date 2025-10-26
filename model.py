import torch
from torch import nn

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(38, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            # Predict player_score
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)
