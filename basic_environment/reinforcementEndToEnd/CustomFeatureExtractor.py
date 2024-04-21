import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym
import torch


class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)



        # Assume input has shape (img_size, img_size, 12)
        self.cnn = nn.Sequential(
            # nn.Conv2d(12, 32, kernel_size=2, stride=1, padding=1),

            # input shape: 216x216x2
            nn.Conv2d(observation_space.shape[0], 16, kernel_size=3, stride=1, padding=1),
            # receptive field: 3x3
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 6x6

            # input shape: 108x108x8
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            # receptive field: 8x8
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 16x16

            # input shape: 54x54x16
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            # receptive field: 18x18
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 36x36

            # input shape: 27x27x32
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            # receptive field: 38x38
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 76x76

            # input shape: 13x13x64
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            # receptive field: 78x78
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 156x156

            # input shape: 6x6x128
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            # receptive field: 158x158
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 316x316

            # input shape: 3x3x256
            nn.Conv2d(512, 1024, kernel_size=3, stride=1, padding=1),
            # receptive field: 318x318
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field: 636x636

            # input shape: 1x1x1024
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
