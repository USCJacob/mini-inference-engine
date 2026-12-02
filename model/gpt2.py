"""
GPT-2：结构是自己写的，权重从 HF 加载。

输入是"压平"的 token，一次 forward 处理多个请求：

    input_ids = [a, b, c1, c2, c3, c4]      # [N]，所有请求本轮的新 token 首尾相接
    positions = [10, 6, 8, 9, 10, 11]       # 每个 token 在自己请求里的位置
    seq_lens  = [1, 1, 4]                   # 每个请求本轮贡献几个 token

除了 attention，所有层都是逐 token 计算的，直接把 [N, hidden] 当矩阵算；
只有 attention 需要按 seq_lens 切开，让每个请求只读写自己在 KVPool 里的块。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import record_function

from .attention import scaled_dot_product_attention


def to_4d(t):
    """[T, H, D] → [1, H, T, D]，scaled_dot_product_attention 要的形状。"""
    return t.transpose(0, 1).unsqueeze(0)


class GPT2Attention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.c_attn = nn.Linear(hidden_size, 3 * hidden_size)   # 一次算出 Q/K/V
        self.c_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, layer, positions, seq_lens, block_tables, kv_pool):
        N, hidden = x.shape

        # 1. 逐 token：一次矩阵乘法算完所有请求的 Q/K/V
        q, k, v = self.c_attn(x).view(N, 3, self.num_heads, self.head_dim).unbind(1)

        # 2. 按请求切段，每段单独做 attention
        outputs = []
        start = 0
        with record_function("attention_loop"):
            for n, block_table in zip(seq_lens, block_tables):
                seg = slice(start, start + n)
                past_len = positions[start].item()     # 这一段之前已经存了几个 token

                past_kv = None
                if past_len > 0:                       # 从池子里读出历史 KV
                    past_k, past_v = kv_pool.read(layer, block_table, past_len)
                    past_kv = (to_4d(past_k), to_4d(past_v))

                out, _ = scaled_dot_product_attention(
                    to_4d(q[seg]), to_4d(k[seg]), to_4d(v[seg]), past_kv=past_kv
                )
                kv_pool.write(layer, block_table, positions[seg], k[seg], v[seg])

                outputs.append(out[0].transpose(0, 1).reshape(n, hidden))
                start += n

        # 3. 拼回 [N, hidden]，再逐 token 做输出投影
        return self.c_proj(torch.cat(outputs))


class GPT2MLP(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.c_fc = nn.Linear(hidden_size, 4 * hidden_size)
        self.c_proj = nn.Linear(4 * hidden_size, hidden_size)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))  # GPT-2 用 tanh 版 GELU


class GPT2Block(nn.Module):
    def __init__(self, hidden_size, num_heads, eps):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_size, eps=eps)
        self.attn = GPT2Attention(hidden_size, num_heads)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = GPT2MLP(hidden_size)

    def forward(self, x, layer, positions, seq_lens, block_tables, kv_pool):
        x = x + self.attn(self.ln_1(x), layer, positions, seq_lens, block_tables, kv_pool)
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    def __init__(self, vocab_size=50257, max_positions=1024,
                 hidden_size=768, num_heads=12, num_layers=6, eps=1e-5):
        super().__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # 参数名和 HF 的 state_dict 保持一致，加载权重时不用改名
        self.wte = nn.Embedding(vocab_size, hidden_size)      # token embedding
        self.wpe = nn.Embedding(max_positions, hidden_size)   # 位置 embedding
        self.h = nn.ModuleList(
            GPT2Block(hidden_size, num_heads, eps) for _ in range(num_layers)
        )
        self.ln_f = nn.LayerNorm(hidden_size, eps=eps)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    @torch.inference_mode()
    def forward(self, input_ids, positions, seq_lens, block_tables, kv_pool):
        """
        input_ids:    [N]  所有请求本轮的新 token
        positions:    [N]  每个 token 在自己请求里的位置
        seq_lens:     list[int]，每个请求本轮的 token 数
        block_tables: list[list[int]]，每个请求的 block_table
        kv_pool:      KVPool，读历史 KV、写入本轮的新 KV

        返回 logits: [num_requests, vocab]，只算每个请求最后一个 token
        """
        x = self.wte(input_ids) + self.wpe(positions)
        for layer, block in enumerate(self.h):
            x = block(x, layer, positions, seq_lens, block_tables, kv_pool)

        # seq_lens=[1,1,4] → 每个请求最后一个 token 的下标 [0, 1, 5]
        last_idx = torch.tensor(seq_lens, device=x.device).cumsum(0) - 1
        return self.lm_head(self.ln_f(x[last_idx]))

    @property
    def device(self):
        return self.lm_head.weight.device

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    @classmethod
    def from_pretrained(cls, model_id="distilbert/distilgpt2", device="cpu", dtype=torch.float32):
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

        model.load_state_dict(state)   # strict：名字或形状对不上会直接报错
        model.lm_head.weight = model.wte.weight   # 和 HF 一样共用一份权重（GPT-2 的 tied embedding）
        return model.to(device=device, dtype=dtype).eval()
