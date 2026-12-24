import torch.nn as nn
from model.MultiAttentionHead import MultiAttentionHead
from model.T_Block_Utils import FeedForward


# One transformer block (pre layer normalization)
class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.dim)
        self.attn = MultiAttentionHead(config)
        self.ln2 = nn.LayerNorm(config.dim)
        self.mlp = FeedForward(config)
        self.drop_shortcut = nn.Dropout(config.dropout)

    # Attention + shortcut, followed by feed forward + shortcut
    def forward(self, x, cache=None):
        x = x + self.drop_shortcut(self.attn(self.ln1(x), cache))
        x = x + self.drop_shortcut(self.mlp(self.ln2(x)))
        return x
