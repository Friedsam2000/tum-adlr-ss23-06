import torch.nn as nn
import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)  # Apply softmax to the last dimension

    def forward(self, x):
        batch, channels, height, width = x.size()
        # Flatten and prepare the dimensions for bmm operation
        query = self.query_conv(x).view(batch, -1, height * width).permute(0, 2, 1)  # B x N x C
        key = self.key_conv(x).view(batch, -1, height * width)  # B x C x N
        value = self.value_conv(x).view(batch, -1, height * width)  # B x C x N

        attention = torch.bmm(query, key)  # Batch matrix multiplication to produce B x N x N
        attention = self.softmax(attention)  # Softmax over the last dimension

        out = torch.bmm(value, attention.permute(0, 2, 1)).view(batch, channels, height, width)
        return out + x  # Include a residual connection

class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)

        self.cnn = nn.Sequential(
            nn.Conv2d(observation_space.shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            # SelfAttention(64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Flatten(),
        )

        # Calculate the output dimension after convolutions and pooling
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = self.cnn(observations)
        return self.linear(features)
