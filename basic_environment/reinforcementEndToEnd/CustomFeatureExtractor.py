import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym
import torch


class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)



        # Assume input has shape (img_size, img_size, 12)
        self.cnn = nn.Sequential(
            # nn.Conv2d(12, 32, kernel_size=2, stride=1, padding=1),

            # input shape: 48x48x8
            nn.Conv2d(observation_space.shape[0], 32, kernel_size=2, stride=1, padding=1),
            # receptive field: 2x2
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 4x4

            # input shape: 24x24x32
            nn.Conv2d(32, 64, kernel_size=2, stride=1, padding=1),
            # receptive field: 3x3
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 6x6

            # input shape:
            nn.Conv2d(64, 128, kernel_size=2, stride=1, padding=1),
            # receptive field: 7x7
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 14x14

            # input shape: 27x27x32
            nn.Conv2d(64, 128, kernel_size=2, stride=1, padding=1),
            # receptive field: 15x15
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 30x30

            # input shape: 13x13x64
            nn.Conv2d(128, 256, kernel_size=2, stride=1, padding=1),
            # receptive field: 31x31
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 62x62


            # input shape: 6x6x128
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
