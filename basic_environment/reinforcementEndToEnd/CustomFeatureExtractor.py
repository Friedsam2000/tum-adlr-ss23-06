import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym
import torch


class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 512):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)



        # Assume input has shape (img_size, img_size, 4)
        self.cnn = nn.Sequential(

            # decide wether pixel is obstacle, agent, goal or empty
            nn.Conv2d(observation_space.shape[0], 4, kernel_size=1, stride=1, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            # receptive field is 1x1
            # dimensions of the output tensor are (4, 24, 24)

            # decide in which direction every pixel is moving
            nn.Conv2d(observation_space.shape[0], 16, kernel_size=1, stride=1, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            # receptive field is 1x1
            # dimensions of the output tensor are (16, 24, 24)

            # increase receptive field
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            # receptive field is increased to 3x3
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field is doubled to 6x6
            # dimensions of the output tensor are (32, 12, 12)

            # increase receptive field
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            # receptive field is increased to 8x8
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field is doubled to 16x16
            # dimensions of the output tensor are (64, 6, 6)

            # increase receptive field
            nn.conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            # receptive field is increased to 18x18
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # receptive field is doubled to 36x36
            # dimensions of the output tensor are (128, 3, 3)


            nn.Flatten(),

            # dimensions of the output tensor are (1152, 1, 1)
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
