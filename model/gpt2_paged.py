"""
PagedAttention 版的 GPT-2：结构和权重都和 GPT2 一样，
唯一的区别是 KV 不再存在每个请求自己的 tensor 里，而是读写共享的 KVPool。
"""
import torch
import torch.nn.functional as F

from .attention import scaled_dot_product_attention
from .gpt2 import GPT2


def to_4d(t):
    """[T, H, D] → [1, H, T, D]，scaled_dot_product_attention 要的形状。"""
    return t.transpose(0, 1).unsqueeze(0)


class PagedGPT2(GPT2):
    def forward(self, input_ids, positions, seq_lens, block_tables, kv_pool):
        """
        和 GPT2.forward 相比：caches 换成了 block_tables + kv_pool，
        也不再返回新的 cache（直接写进了 kv_pool）。
        """
        x = self.wte(input_ids) + self.wpe(positions)

        for layer, block in enumerate(self.h):
            x = x + self.paged_attention(
                block.attn, block.ln_1(x), layer,
                positions, seq_lens, block_tables, kv_pool,
            )
            h = F.gelu(block.mlp["c_fc"](block.ln_2(x)), approximate="tanh")
            x = x + block.mlp["c_proj"](h)

        last_idx = torch.tensor(seq_lens).cumsum(0) - 1
        return self.lm_head(self.ln_f(x[last_idx]))

    @staticmethod
    def paged_attention(attn, x, layer, positions, seq_lens, block_tables, kv_pool):
        N, hidden = x.shape
        H, D = attn.num_heads, attn.head_dim

        q, k, v = attn.c_attn(x).split(hidden, dim=-1)
        q, k, v = q.view(N, H, D), k.view(N, H, D), v.view(N, H, D)

        outputs = []
        start = 0
        for n, block_table in zip(seq_lens, block_tables):
            seg = slice(start, start + n)
            seg_positions = positions[seg]
            past_len = seg_positions[0].item()    # 这一段之前已经存了几个 token

            # 1. 从池子里读出历史 KV
            past_kv = None
            if past_len > 0:
                past_k, past_v = kv_pool.read(layer, block_table, past_len)
                past_kv = (to_4d(past_k), to_4d(past_v))

            # 2. attention：和之前完全一样，复用你写的函数
            out, _ = scaled_dot_product_attention(
                to_4d(q[seg]), to_4d(k[seg]), to_4d(v[seg]), past_kv=past_kv
            )

            # 3. 把这一段新的 K/V 写进池子，下一轮就能读到
            kv_pool.write(layer, block_table, seg_positions, k[seg], v[seg])

            outputs.append(out[0].transpose(0, 1).reshape(n, hidden))
            start += n

        return attn.c_proj(torch.cat(outputs))
