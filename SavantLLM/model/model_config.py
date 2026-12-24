from dataclasses import dataclass


@dataclass
class SavantConfig:
    vocab_size: int = 26624
    dim: int = 768
    num_layers: int = 11
    num_heads: int = 12
    context_length: int = 2048
    dropout: float = 0.1

    # Each head should get the same number of dimensions
    def __post_init__(self):
        if self.dim % self.num_heads:
            raise ValueError("dim must be divisible by num_heads")

    # Small version for testing the training loop on CPU
    @classmethod
    def tiny(cls, vocab_size=26624):
        return cls(vocab_size, dim=96, num_layers=2, num_heads=3, context_length=256)
