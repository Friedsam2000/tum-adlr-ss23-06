import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym
import torch


class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 512):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)


        self.cnn = nn.Sequential(
            # input has shape 120,120,1

            nn.Conv2d(observation_space.shape[0], 4, kernel_size=3, stride=1, padding=1),
            # shape 120,120,4
            # receptive field 3x3
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # shape 60,60,4
            # receptive field 4x4

            nn.Conv2d(4, 8, kernel_size=3, stride=1, padding=1),
            # shape 60,60,8
            # receptive field 8x8
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # shape 30,30,8
            # receptive field 10x10

            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1),
            # shape 30,30,16
            # receptive field 18x18
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # shape 15,15,16
            # receptive field 26x26

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            # shape 15,15,32
            # receptive field 42x42
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # shape 7,7,32
            # receptive field 58x58


            nn.Flatten(),
            # shape 1568
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),

            # shape 512
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))
        # shape 512
