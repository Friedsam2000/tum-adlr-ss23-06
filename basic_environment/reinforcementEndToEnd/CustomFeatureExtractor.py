import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym
import torch


class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)



        # Assume input has shape (img_size, img_size, 12)
        self.cnn = nn.Sequential(

            # input shape 216x216x3
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # input shape 53x53x32
            nn.MaxPool2d(kernel_size=2, stride=2),

            # input shape 26x26x32
            nn.Conv2d(32, 64, kernel_size=4, stride=2),

            # input shape 12x12x64
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # input shape 5x5x64
            nn.Conv2d(64, 64, kernel_size=3, stride=1),

            # input shape 3x3x64
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))
