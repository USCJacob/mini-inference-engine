# run.py
"""
    python run.py           # 演示：打印每一轮的调度过程、生成结果和指标
    python run.py --bench   # 对比 naive / smart 两种调度策略的指标

改下面的 CONFIG 观察指标变化：num_blocks 越小抢占越多，token_budget 越大切块越少。
"""
import sys

from transformers import AutoTokenizer

from engine import EngineConfig, LLMEngine, make_requests
from engine.metrics import print_comparison, summarize
from model.gpt2 import GPT2

MODEL_ID = "distilbert/distilgpt2"
MAX_NEW_TOKENS = 16
CONFIG = EngineConfig(num_blocks=10, block_size=4, token_budget=8, max_running=4)

PROMPTS = [
    "Hello, my name is",
    "The history of the Roman Empire is long and complicated. "
    "It began when a small city on the Tiber river",
    "I like",
    "Once upon a time",
    "The best way to learn programming is",
    "In the middle of the night, the old lighthouse keeper heard a strange sound",
    "My favorite food is",
    "Scientists have recently discovered that",
]


def run(model, tokenizer, config, verbose=False):
    engine = LLMEngine(model, config)
    requests = engine.generate(make_requests(tokenizer, PROMPTS, MAX_NEW_TOKENS), verbose)
    total_time = max(r.token_times[-1] for r in requests) - requests[0].arrival_time
    return requests, summarize(requests, total_time)


def demo(model, tokenizer):
    requests, metrics = run(model, tokenizer, CONFIG, verbose=True)
    print()
    for req, prompt in zip(requests, PROMPTS):
        print(f"{req.name}: {prompt[:30]!r:>34} → {tokenizer.decode(req.output_ids)!r}")
    print()
    print_comparison({"本次运行": metrics})


def bench(model, tokenizer):
    run(model, tokenizer, CONFIG)   # 预热一次，避免第一次运行偏慢
    naive_reqs, naive = run(model, tokenizer, EngineConfig(**{**vars(CONFIG), "smart_policy": False}))
    smart_reqs, smart = run(model, tokenizer, EngineConfig(**{**vars(CONFIG), "smart_policy": True}))

    for a, b in zip(naive_reqs, smart_reqs):
        assert a.output_ids == b.output_ids, f"{a.name} 两种策略的输出不一致！"

    total = sum(len(r.prompt_ids) + MAX_NEW_TOKENS for r in naive_reqs)
    capacity = CONFIG.num_blocks * CONFIG.block_size
    print(f"{len(PROMPTS)} 个请求共需 {total} 个 token 的 KV；KV cache 只有 {capacity} 个 token\n")
    print_comparison({"naive": naive, "smart": smart})
    print("\n✅ 两种策略的生成结果完全一致（时间类指标有 ±10% 噪声，以确定性指标为准）")


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = GPT2.from_pretrained(MODEL_ID)
    bench(model, tokenizer) if "--bench" in sys.argv else demo(model, tokenizer)
