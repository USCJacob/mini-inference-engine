"""
E1：搬上 GPU。回答三个问题——
  1. 不 sync 就计时，会测出什么？
  2. GPU 上 fp32 / fp16 / bf16 的输出，和 HF（CPU fp32）还一样吗？
  3. distilgpt2 在 GPU 上比 CPU 快多少？

    python bench/e1_check.py
"""
import time

import torch

from common import DTYPES, GPT2, EngineConfig, LLMEngine, pick_device, sync

MODEL_ID = "distilbert/distilgpt2"
PROMPTS = [
    "Hello, my name is",
    "The history of the Roman Empire is long and complicated. It began when",
    "I like",
    "Once upon a time",
    "The best way to learn programming is",
    "Scientists have recently discovered that",
]
MAX_NEW_TOKENS = 32


def show_device(device):
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU：{p.name}，显存 {p.total_memory / 1e9:.0f} GB，{p.multi_processor_count} 个 SM")
    else:
        print(f"device：{device}")


def async_demo(device):
    print("\n[1] GPU 是异步的")
    a = torch.randn(4096, 4096, device=device)
    for _ in range(3):
        a @ a                                    # 预热
    sync(device)

    t = time.perf_counter()
    for _ in range(20):
        a @ a
    no_sync = time.perf_counter() - t
    sync(device)

    t = time.perf_counter()
    for _ in range(20):
        a @ a
    sync(device)
    with_sync = time.perf_counter() - t
    print(f"  20 次 4096×4096 矩阵乘：不 sync 测到 {1000 * no_sync:.1f} ms，sync 后测到 {1000 * with_sync:.1f} ms")


def hf_reference(tokenizer):
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()
    out = []
    for p in PROMPTS:
        ids = tokenizer(p, return_tensors="pt").input_ids
        gen = hf.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                          max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
        out.append(gen[0, ids.shape[1]:].tolist())
    return out


def generate(model, tokenizer):
    from engine import make_requests
    engine = LLMEngine(model, EngineConfig(num_blocks=256, token_budget=256, max_running=8))
    reqs = make_requests(tokenizer, PROMPTS, MAX_NEW_TOKENS)
    sync(model.device)
    t = time.perf_counter()
    engine.generate(reqs)
    sync(model.device)
    return [r.output_ids for r in reqs], time.perf_counter() - t


def correctness_and_speed(device, tokenizer):
    expected = hf_reference(tokenizer)
    total = sum(len(e) for e in expected)
    print(f"\n[2][3] 和 HF（CPU fp32）比，每个 prompt 生成 {MAX_NEW_TOKENS} 个 token")
    print(f"  {'device':<6} {'dtype':<5} {'一致 token':>12} {'完全一致的 prompt':>16} {'耗时 (ms)':>10}")
    for dev in ["cpu", device] if device != "cpu" else ["cpu"]:
        for name in ["fp32", "fp16", "bf16"]:
            if dev == "cpu" and name != "fp32":
                continue
            try:
                model = GPT2.from_pretrained(MODEL_ID, device=dev, dtype=DTYPES[name])
                generate(model, tokenizer)                     # 预热
                got, secs = generate(model, tokenizer)
            except Exception as e:                             # 有的 device 不支持某些 dtype
                print(f"  {dev:<6} {name:<5} 跑不了：{type(e).__name__}: {str(e)[:60]}")
                continue
            same = sum(a == b for g, e in zip(got, expected) for a, b in zip(g, e))
            exact = sum(g == e for g, e in zip(got, expected))
            print(f"  {dev:<6} {name:<5} {same:>6}/{total:<5} {exact:>10}/{len(PROMPTS):<5} {1000 * secs:>10.0f}")


if __name__ == "__main__":
    from transformers import AutoTokenizer
    device = pick_device()
    show_device(device)
    if device != "cpu":
        async_demo(device)
    correctness_and_speed(device, AutoTokenizer.from_pretrained(MODEL_ID))
