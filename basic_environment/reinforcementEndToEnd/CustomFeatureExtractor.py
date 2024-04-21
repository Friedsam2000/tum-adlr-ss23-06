import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class CustomFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super(CustomFeatureExtractor, self).__init__(observation_space, features_dim)
        # Adjust the initial Linear layer to match your flattened input size
        input_dim = observation_space.shape[0] * observation_space.shape[1] * observation_space.shape[2]
        self.network = nn.Sequential(
            nn.Linear(input_dim, 2048),  # Significantly larger first layer
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),  # Keeping the middle layer wide
            nn.ReLU(),
            nn.Linear(1024, 1024),  # Keeping the middle layer wide
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim)
        )

    def forward(self, observations):
        # Use reshape to handle non-contiguous tensors
        observations = observations.reshape(observations.size(0), -1)
        return self.network(observations)
