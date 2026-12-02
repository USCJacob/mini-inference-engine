# run.py
"""
    python run.py           # 演示：打印每一轮的调度过程、生成结果和指标
    python run.py --bench   # 对比 naive / smart 两种调度策略的指标
    python run.py --prefix  # 对比 prefix cache 关 / 开
    加 --device cuda / mps 在 GPU 上跑（默认 cpu）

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

# 共用一段 system prompt（18 个 token = 4 个满块 + 2 个零头）
SYSTEM = "You are a helpful assistant. Answer the question below in one short sentence.\nQuestion:"
SHARED_PROMPTS = [SYSTEM + q for q in [
    " What is the capital of France?",
    " Why is the sky blue?",
    " How do plants make food?",
    " What is two plus two?",
    " Who wrote Romeo and Juliet?",
    " What is the largest ocean?",
    " How far away is the Moon?",
    " What do bees make?",
]]


def run(model, tokenizer, config, verbose=False, prompts=PROMPTS):
    engine = LLMEngine(model, config)
    requests = engine.generate(make_requests(tokenizer, prompts, MAX_NEW_TOKENS), verbose)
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
    naive_reqs, naive = run(model, tokenizer, with_(CONFIG, smart_policy=False))
    smart_reqs, smart = run(model, tokenizer, with_(CONFIG, smart_policy=True))

    for a, b in zip(naive_reqs, smart_reqs):
        assert a.output_ids == b.output_ids, f"{a.name} 两种策略的输出不一致！"

    total = sum(len(r.prompt_ids) + MAX_NEW_TOKENS for r in naive_reqs)
    capacity = CONFIG.num_blocks * CONFIG.block_size
    print(f"{len(PROMPTS)} 个请求共需 {total} 个 token 的 KV；KV cache 只有 {capacity} 个 token\n")
    print_comparison({"naive": naive, "smart": smart})
    print("\n✅ 两种策略的生成结果完全一致（时间类指标有 ±10% 噪声，以确定性指标为准）")


def with_(config, **changes):
    return EngineConfig(**{**vars(config), **changes})


def prefix(model, tokenizer):
    run(model, tokenizer, CONFIG)   # 预热
    cases = [
        ("共用 system prompt（块充足）", SHARED_PROMPTS, with_(CONFIG, num_blocks=64)),
        ("各不相同的 prompt（块很紧，会抢占）", PROMPTS, CONFIG),
    ]
    for title, prompts, config in cases:
        off_reqs, off = run(model, tokenizer, with_(config, enable_prefix_cache=False), prompts=prompts)
        on_reqs, on = run(model, tokenizer, with_(config, enable_prefix_cache=True), prompts=prompts)
        for a, b in zip(off_reqs, on_reqs):
            assert a.output_ids == b.output_ids, f"{a.name} 开关 prefix cache 输出不一致！"
        print(f"\n=== {title}：{config.num_blocks} 块，max_running={config.max_running} ===")
        print_comparison({"cache 关": off, "cache 开": on})
    print("\n✅ 开关 prefix cache 生成结果完全一致")


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    model = GPT2.from_pretrained(MODEL_ID, device=device)
    if "--bench" in sys.argv:
        bench(model, tokenizer)
    elif "--prefix" in sys.argv:
        prefix(model, tokenizer)
    else:
        demo(model, tokenizer)
