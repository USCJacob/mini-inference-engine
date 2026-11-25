import math

import torch


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """
    q/k/v:
        [batch_size, num_heads, new_len, head_dim]

    past_kv:
        历史 K/V，各为：
        [batch_size, num_heads, past_len, head_dim]

    返回：
        output:
            [batch_size, num_heads, new_len, head_dim]
        present_kv:
            包含历史和本次 token 的完整 K/V
    """
    new_len = q.shape[-2]
    head_dim = q.shape[-1]
    past_len = 0

    # 1. 拼接历史 KV cache。
    if past_kv is not None:
        past_k, past_v = past_kv
        past_len = past_k.shape[-2]

        # dim=-2 是序列维度。
        k = torch.cat([past_k, k], dim=-2)
        v = torch.cat([past_v, v], dim=-2)

    present_kv = (k, v)
    total_len = k.shape[-2]

    # 2. 计算 Q 和 K 的相似度，并缩放。
    # [B, H, new_len, D] @ [B, H, D, total_len]
    # → [B, H, new_len, total_len]
    scores = q @ k.transpose(-2, -1)
    scores = scores / math.sqrt(head_dim)

    # 3. Causal mask：每个 query 只能看到自己及之前的位置。
    #
    # 例如 past_len=3、new_len=2：
    # query_positions = [3, 4]
    # key_positions   = [0, 1, 2, 3, 4]
    query_positions = past_len + torch.arange(
        new_len, device=q.device
    )
    key_positions = torch.arange(total_len, device=q.device)

    # [new_len, total_len]，True 表示需要屏蔽。
    causal_mask = (
        key_positions[None, :] > query_positions[:, None]
    )

    # 自动广播到所有 batch 和 heads。
    scores = scores.masked_fill(causal_mask, float("-inf"))

    # 4. 沿 key 维度归一化，得到 attention 权重。
    # 使用 float32 计算 softmax，再转回 V 的 dtype。
    weights = torch.softmax(
        scores, dim=-1, dtype=torch.float32
    ).to(v.dtype)

    # 5. 对 V 加权求和。
    # [B, H, new_len, total_len] @ [B, H, total_len, D]
    # → [B, H, new_len, D]
    output = weights @ v

    return output, present_kv
