import torch
import torch.nn as nn
import torch.nn.functional as F


# Defining the query, key and value matrices for all the heads
class MultiAttentionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.dim
        self.num_heads = config.num_heads
        self.head_dim = dim // self.num_heads
        self.W_query = nn.Linear(dim, dim, bias=False)
        self.W_key = nn.Linear(dim, dim, bias=False)
        self.W_value = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = config.dropout

    # Multi head self attention
    def forward(self, x, cache=None):
        batch, tokens, dim = x.shape

        # (batch, tokens, 768) to (batch, 12 heads, tokens, 64)
        def split_heads(projection):
            return projection(x).view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

        query = split_heads(self.W_query)
        key = split_heads(self.W_key)
        value = split_heads(self.W_value)

        # Save K and V for this block. The next query can attend to all the tokens so far
        if cache is not None:
            if cache:
                key = torch.cat((cache["key"], key), dim=2)
                value = torch.cat((cache["value"], value), dim=2)
            cache["key"], cache["value"] = key, value

        # Only the full sequence needs the triangular mask (a single new token has no future tokens)
        context = F.scaled_dot_product_attention(
            query, key, value, is_causal=tokens > 1,
            dropout_p=self.dropout if self.training else 0.0
        )
        # Combining the 12 heads back together
        context = context.transpose(1, 2).contiguous().view(batch, tokens, dim)
        return self.out_proj(context)
