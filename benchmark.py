# benchmark.py
from statistics import median
from time import perf_counter

import torch

from engine.generation import generate
from model.transformer import Transformer


@torch.inference_mode()
def generate_without_cache(model, input_ids, max_new_tokens):
    """V0：每轮把完整序列送入模型。"""
    ids = input_ids
    for _ in range(max_new_tokens):
        logits, _ = model(ids)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_token], dim=1)
    return ids


def measure(fn, model, prompt, new_tokens):
    fn(model, prompt, new_tokens)  # 预热一次
    times = []
    for _ in range(5):
        start = perf_counter()
        fn(model, prompt, new_tokens)
        times.append(perf_counter() - start)
    return median(times)


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Transformer().cpu().eval()
    new_tokens = 64

    print("prompt长度 | V0耗时(ms) | V1耗时(ms) | 加速比")
    for prompt_len in (16, 64, 256):
        prompt = torch.randint(0, 100, (1, prompt_len))
        v0 = measure(generate_without_cache, model, prompt, new_tokens)
        v1 = measure(generate, model, prompt, new_tokens)

        print(f"{prompt_len:>10} | {v0 * 1000:>10.1f} | "
              f"{v1 * 1000:>10.1f} | {v0 / v1:.2f}x")