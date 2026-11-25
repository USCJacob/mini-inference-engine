from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .generation import step


@dataclass
class Request:
    name: str
    prompt_ids: torch.Tensor       # [1, prompt_len]，不带 padding
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    cache: DynamicCache | None = None
    next_input: torch.Tensor | None = None  # 上轮选出的 token，[1, 1]


def decode_batch(forward, requests):
    """让所有已完成 prefill 的请求一起 decode 一步。"""
    lengths = [req.cache.get_seq_length() for req in requests]
    max_len = max(lengths)
    layers = []

    for i in range(len(requests[0].cache.layers)):
        keys, values = [], []
        for req, length in zip(requests, lengths):
            layer = req.cache.layers[i]

            # K/V 是 [1, H, T, D]，只在 T 维左侧补零
            pad = (0, 0, max_len - length, 0)
            keys.append(F.pad(layer.keys, pad))
            values.append(F.pad(layer.values, pad))

        layers.append((torch.cat(keys, dim=0), torch.cat(values, dim=0)))

    batch_cache = DynamicCache(layers)
    inputs = torch.cat([req.next_input for req in requests], dim=0)  # [B, 1]

    # mask 同时覆盖历史缓存和本轮输入，所以宽度是 max_len + 1
    mask = inputs.new_zeros((len(requests), max_len + 1))
    for row, length in enumerate(lengths):
        mask[row, -(length + 1):] = 1

    tokens, updated_cache = step(
        forward, inputs, cache=batch_cache, attention_mask=mask
    )

    for row, (req, length) in enumerate(zip(requests, lengths)):
        # 去掉左侧 padding，只保存这条请求自己的 KV
        valid_len = length + 1
        req.cache = DynamicCache([
            (
                layer.keys[row:row + 1, :, -valid_len:, :].clone(),
                layer.values[row:row + 1, :, -valid_len:, :].clone(),
            )
            for layer in updated_cache.layers
        ])
        req.next_input = tokens[row:row + 1]
        req.output_ids.append(req.next_input.item())


@torch.inference_mode()
def run_scheduler(forward, requests, capacity=2):
    if capacity < 1:
        raise ValueError("capacity 必须大于 0")

    waiting = deque(req for req in requests if req.max_new_tokens > 0)
    running = []
    iteration = 0

    while waiting or running:
        iteration += 1

        # 这一轮开始前，running 里的老请求已经完成了 prefill
        decoding = running.copy()
        admitted = []

        while waiting and len(running) < capacity:
            req = waiting.popleft()
            running.append(req)
            admitted.append(req)

        print(f"轮次 {iteration}  "
              f"prefill={[r.name for r in admitted]}  "
              f"decode={[r.name for r in decoding]}")

        # 新请求：完整 prompt 做一次 prefill，得到第一个输出 token
        for req in admitted:
            req.next_input, req.cache = step(
                forward,
                req.prompt_ids,
                attention_mask=torch.ones_like(req.prompt_ids),
            )
            req.output_ids.append(req.next_input.item())

        # 老请求：合起来调用一次模型，每条各生成一个 token
        if decoding:
            decode_batch(forward, decoding)

        survivors = []
        for req in running:
            if len(req.output_ids) < req.max_new_tokens:
                survivors.append(req)
            else:
                req.cache = None
                req.next_input = None
        running = survivors