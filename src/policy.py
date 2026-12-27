from math import sqrt

from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class BoardFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=64)
        self.layers = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, self.features_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.layers(observations)


class MinesweeperCNN(MaskableActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        # Empty MLP branches pass the shared spatial features through unchanged.
        kwargs.update(features_extractor_class=BoardFeatures, net_arch=[], normalize_images=False)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule):
        self._build_mlp_extractor()
        # Flatten only after scoring each tile, in the same order as action_masks().
        self.action_net = nn.Sequential(nn.Conv2d(self.features_dim, 1, 1), nn.Flatten())
        self.value_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        if self.ortho_init:
            self.features_extractor.apply(lambda layer: self.init_weights(layer, gain=sqrt(2)))
            self.init_weights(self.action_net[0], gain=0.01)
            self.init_weights(self.value_net[2], gain=sqrt(2))
            self.init_weights(self.value_net[-1], gain=1)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )
