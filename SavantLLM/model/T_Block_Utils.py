import torch.nn as nn


# Expanding each token from 768 to 3072 dimensions and projecting it back to 768
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.dim, 4 * config.dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.dim, config.dim),
        )

    # Same 2 linear layers and GELU applied to each token separately
    def forward(self, x):
        return self.layers(x)
