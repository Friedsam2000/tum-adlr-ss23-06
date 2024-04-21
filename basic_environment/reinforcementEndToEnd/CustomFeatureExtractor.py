import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.gelu1 = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.gelu2 = nn.GELU()

        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        output = self.conv1(x)
        output = self.gelu1(output)
        output = self.conv2(output)
        output = self.gelu2(output)

        if self.downsample is not None:
            identity = self.downsample(identity)

        output = output + identity
        output = self.gelu2(output)
        return output

class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)

        self.cnn = nn.Sequential(
            ResidualBlock(observation_space.shape[0], 8),  # Output shape: (8, 96, 96), RF: 3x3
            nn.MaxPool2d(kernel_size=2, stride=2),  # Output shape: (8, 48, 48), RF: 6x6

            ResidualBlock(8, 16),  # Output shape: (16, 48, 48), RF: 10x10
            nn.MaxPool2d(kernel_size=2, stride=2),  # Output shape: (16, 24, 24), RF: 20x20

            ResidualBlock(16, 32),  # Output shape: (32, 24, 24), RF: 24x24
            nn.MaxPool2d(kernel_size=2, stride=2),  # Output shape: (32, 12, 12), RF: 48x48

            ResidualBlock(32, 64),  # Output shape: (64, 12, 12), RF: 52x52
            nn.MaxPool2d(kernel_size=2, stride=2),  # Output shape: (64, 6, 6), RF: 104x104

            ResidualBlock(64, 128),  # Output shape: (128, 6, 6), RF: 108x108
            nn.MaxPool2d(kernel_size=2, stride=2),  # Output shape: (128, 3, 3), RF: 216x216

            ResidualBlock(128, 256),  # Output shape: (256, 3, 3), RF: 220x220
            nn.MaxPool2d(kernel_size=2, stride=2),  # Output shape: (256, 1, 1), RF: 440x440

            nn.Flatten(),
        )

        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.GELU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))
