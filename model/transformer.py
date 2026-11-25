import torch
import torch.nn as nn

from .transformer_block import TransformerBlock


class Transformer(nn.Module):
    def __init__(self, vocab_size=100, hidden_size=128,
                 num_heads=4, num_layers=2):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_size)

        self.layers = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(hidden_size)

        self.lm_head = nn.Linear(
            hidden_size, vocab_size, bias=False
        )

    def forward(self, input_ids, past_key_values=None):
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError("缓存数量必须和 Transformer 层数一致")

        x = self.embedding(input_ids)  # [B, new_len, hidden_size]
        new_key_values = []

        for i, layer in enumerate(self.layers):
            # 首次 prefill 时，每层的历史缓存都是 None
            past_kv = None if past_key_values is None else past_key_values[i]

            x, present_kv = layer(x, past_kv=past_kv)
            new_key_values.append(present_kv)

        x = self.norm(x)
        logits = self.lm_head(x)  # [B, new_len, vocab_size]

        return logits, new_key_values