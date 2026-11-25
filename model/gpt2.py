"""
自己实现的 GPT-2，输入是"压平"的 token，可以一次 forward 处理多个请求。

和 HF 的 [B, T] + padding 不同，这里所有请求的新 token 首尾相接：

    input_ids = [a, b, c1, c2, c3, c4]      # [N]
    positions = [10, 6, 8, 9, 10, 11]       # 每个 token 在自己请求里的位置
    seq_lens  = [1, 1, 4]                   # 每个请求本轮贡献几个 token

除了 attention，所有层都是逐 token 计算的，直接把 [N, hidden] 当矩阵算；
只有 attention 需要按 seq_lens 切开，让每个请求只看自己的 KV cache。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import scaled_dot_product_attention


class GPT2Attention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.c_attn = nn.Linear(hidden_size, 3 * hidden_size)  # 一次算出 Q/K/V
        self.c_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, seq_lens, past_kvs):
        """
        x:        [N, hidden]
        seq_lens: 每个请求本轮的 token 数，sum(seq_lens) == N
        past_kvs: 每个请求本层的历史 (K, V)，各为 [1, H, past_len, D]；新请求为 None
        """
        N, hidden = x.shape

        # 1. 逐 token：一次矩阵乘法算完所有请求的 Q/K/V
        q, k, v = self.c_attn(x).split(hidden, dim=-1)        # 各 [N, hidden]

        # 2. 按请求切段，每段单独做 attention
        outputs, presents = [], []
        start = 0
        for n, past_kv in zip(seq_lens, past_kvs):
            # [n, hidden] → [1, H, n, D]，正好是 scaled_dot_product_attention 要的形状
            def split_heads(t):
                return t[start:start + n].view(n, self.num_heads, self.head_dim) \
                                         .transpose(0, 1).unsqueeze(0)

            out, present = scaled_dot_product_attention(
                split_heads(q), split_heads(k), split_heads(v), past_kv=past_kv
            )
            # [1, H, n, D] → [n, hidden]
            outputs.append(out[0].transpose(0, 1).reshape(n, hidden))
            presents.append(present)
            start += n

        # 3. 拼回 [N, hidden]，再逐 token 做输出投影
        return self.c_proj(torch.cat(outputs)), presents


class GPT2Block(nn.Module):
    def __init__(self, hidden_size, num_heads, eps):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_size, eps=eps)
        self.attn = GPT2Attention(hidden_size, num_heads)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = nn.ModuleDict({
            "c_fc": nn.Linear(hidden_size, 4 * hidden_size),
            "c_proj": nn.Linear(4 * hidden_size, hidden_size),
        })

    def forward(self, x, seq_lens, past_kvs):
        attn_out, presents = self.attn(self.ln_1(x), seq_lens, past_kvs)
        x = x + attn_out

        h = self.mlp["c_fc"](self.ln_2(x))
        h = F.gelu(h, approximate="tanh")   # GPT-2 用的是 tanh 近似版 GELU
        x = x + self.mlp["c_proj"](h)
        return x, presents


class GPT2(nn.Module):
    def __init__(self, vocab_size=50257, max_positions=1024,
                 hidden_size=768, num_heads=12, num_layers=6, eps=1e-5):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, hidden_size)      # token embedding
        self.wpe = nn.Embedding(max_positions, hidden_size)   # 位置 embedding
        self.h = nn.ModuleList(
            GPT2Block(hidden_size, num_heads, eps) for _ in range(num_layers)
        )
        self.ln_f = nn.LayerNorm(hidden_size, eps=eps)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, positions, seq_lens, caches):
        """
        input_ids: [N]   所有请求本轮的新 token，压平
        positions: [N]   每个 token 在自己请求里的位置
        seq_lens:  list[int]，每个请求本轮的 token 数
        caches:    list，每个请求一项：None（还没有 cache）或 [每层的 (K, V)]

        返回：
            logits:     [num_requests, vocab]，只算每个请求最后一个 token
            new_caches: 和 caches 结构相同，已经加上本轮的 K/V
        """
        x = self.wte(input_ids) + self.wpe(positions)          # [N, hidden]

        new_caches = [[] for _ in seq_lens]
        for i, block in enumerate(self.h):
            past_kvs = [None if c is None else c[i] for c in caches]
            x, presents = block(x, seq_lens, past_kvs)
            for r, present in enumerate(presents):
                new_caches[r].append(present)

        # 每个请求只需要最后一个 token 的 logits：
        # seq_lens=[1,1,4] → 末尾下标 [0, 1, 5]
        last_idx = torch.tensor(seq_lens, device=x.device).cumsum(0) - 1
        logits = self.lm_head(self.ln_f(x[last_idx]))
        return logits, new_caches

    @classmethod
    def from_pretrained(cls, model_id="distilbert/distilgpt2"):
        """借用 HF 的权重，结构用我们自己的代码。"""
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(model_id)
        cfg = hf.config
        model = cls(cfg.vocab_size, cfg.n_positions, cfg.n_embd,
                    cfg.n_head, cfg.n_layer, cfg.layer_norm_epsilon)

        state = {}
        for name, w in hf.state_dict().items():
            name = name.removeprefix("transformer.")
            # HF GPT-2 用 Conv1D 存线性层，权重是 [in, out]；nn.Linear 要 [out, in]
            if name.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
                w = w.t()
            state[name] = w

        model.load_state_dict(state)   # 默认 strict：名字对不上会直接报错
        return model.eval()
