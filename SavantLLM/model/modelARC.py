import math
import torch
import torch.nn as nn
from model.TransformerBlock import TransformerBlock
from model.model_config import SavantConfig


# Defining the main architecture
class SavantLLM(nn.Module):
    def __init__(self, config: SavantConfig):
        super().__init__()
        self.config = config

        # tokens to embedding vectors + pos embeddings + dropout
        self.tok_emb = nn.Embedding(config.vocab_size, config.dim)
        self.pos_emb = nn.Embedding(config.context_length, config.dim)
        self.drop = nn.Dropout(config.dropout)
        # The 11 block stack
        self.blocks = nn.Sequential(*[TransformerBlock(config) for _ in range(config.num_layers)])

        # Final output head (using the same weights as the token embeddings)
        self.lnf = nn.LayerNorm(config.dim)
        self.out = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.out.weight = self.tok_emb.weight

        # 2 shortcuts per block, scaling down both projections at initialization
        for block in self.blocks:
            for proj in (block.attn.out_proj, block.mlp.layers[-1]):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * config.num_layers))

    # GPT2 initialization for the linear layers and embeddings
    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    # During training we pass the whole sequence, during generation we can reuse the previous keys and values
    def forward(self, tokens, last_only=False, output_start=0, cache=None):
        seq_len = tokens.size(1)
        start = 0
        if cache is not None and cache[0]:
            start = cache[0]["key"].size(2)
            if seq_len != 1:
                raise ValueError("After caching the prompt, pass one new token at a time")
        if not 0 < seq_len <= self.config.context_length - start:
            raise ValueError("Sequence exceeds context or is empty")

        # The next token starts where the prompt ended
        positions = torch.arange(start, start + seq_len, device=tokens.device)
        x = self.drop(self.tok_emb(tokens) + self.pos_emb(positions))
        if cache is None:
            x = self.blocks(x)
        else:
            for i, block in enumerate(self.blocks):
                x = block(x, cache[i])

        # No need to calculate scores for the whole vocab at every position when generating
        if last_only:
            x = x[:, -1:, :]
        elif output_start:
            x = x[:, output_start:, :]
        return self.out(self.lnf(x))
