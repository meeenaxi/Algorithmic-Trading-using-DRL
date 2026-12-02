"""Custom CNN feature extractor for the PPO policy.

The observation is treated as an "image" with one channel per feature
(n_signals), a height of ``window_length`` days and a width of 1. Two
temporal convolutions learn patterns across time, then a linear layer
compresses everything into a ``features_dim`` vector shared by the actor
and critic heads.
"""

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CustomCNN(BaseFeaturesExtractor):
    """Temporal CNN over input of shape (n_signals, window_length, 1)."""

    def __init__(self, observation_space, features_dim: int = 64):
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=(3, 1)),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=(3, 1)),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Infer the flattened size with a dummy forward pass.
        with torch.no_grad():
            sample = torch.zeros((1, *observation_space.shape))
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))
