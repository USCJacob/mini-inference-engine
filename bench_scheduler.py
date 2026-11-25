# bench_scheduler.py
"""
对比两种调度策略：原来的（naive）vs 改进的（smart）。
同一批请求、同样大小的 KV cache，看指标差多少。

    python bench_scheduler.py            # 只看指标
    python bench_scheduler.py -v         # 同时打印每一轮的调度过程
"""
import sys

from transformers import AutoTokenizer

from engine.block_manager import BlockManager, KVPool
from engine.metrics import print_comparison, summarize
from engine.paged_scheduler import Request, run_scheduler
from model.gpt2_paged import PagedGPT2

MODEL_ID = "distilbert/distilgpt2"
BLOCK_SIZE = 4
NUM_BLOCKS = 10          # 改大 → 抢占变少，两种策略差别变小；最少 10（B 一个请求就要 10 块）
TOKEN_BUDGET = 8
MAX_RUNNING = 4
MAX_NEW_TOKENS = 16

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


def run(model, tokenizer, smart, verbose):
    attn = model.h[0].attn
    pool = KVPool(len(model.h), NUM_BLOCKS, BLOCK_SIZE, attn.num_heads, attn.head_dim)
    block_manager = BlockManager(NUM_BLOCKS, BLOCK_SIZE)
    requests = [Request(chr(ord("A") + i), tokenizer(p).input_ids, MAX_NEW_TOKENS)
                for i, p in enumerate(PROMPTS)]

    if verbose:
        print(f"\n===== {'smart' if smart else 'naive'} =====")
    run_scheduler(model, requests, pool, block_manager, token_budget=TOKEN_BUDGET,
                  max_running=MAX_RUNNING, verbose=verbose, smart_policy=smart)
    total_time = max(r.token_times[-1] for r in requests) - requests[0].arrival_time
    return requests, summarize(requests, total_time)


def main():
    verbose = "-v" in sys.argv
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = PagedGPT2.from_pretrained(MODEL_ID)

    run(model, tokenizer, smart=False, verbose=False)   # 预热一次，避免第一次运行偏慢

    naive_reqs, naive = run(model, tokenizer, smart=False, verbose=verbose)
    try:
        smart_reqs, smart = run(model, tokenizer, smart=True, verbose=verbose)
    except NotImplementedError:
        smart_reqs = smart = None   # TODO(8)(9) 还没写，先只看 naive

    total = sum(len(tokenizer(p).input_ids) + MAX_NEW_TOKENS for p in PROMPTS)
    print(f"\n{len(PROMPTS)} 个请求，共需 {total} 个 token 的 KV；"
          f"KV cache 只有 {NUM_BLOCKS} 块 × {BLOCK_SIZE} = {NUM_BLOCKS * BLOCK_SIZE} 个 token\n")

    if smart is None:
        print_comparison({"naive": naive})
        print("\n（smart 策略的 TODO(8)(9) 还没实现，写完后这里会出现对比）")
        return

    # 调度策略只影响"什么时候算"，不应该影响"算出来是什么"
    for a, b in zip(naive_reqs, smart_reqs):
        assert a.output_ids == b.output_ids, f"{a.name} 两种策略的输出不一致！"

    print_comparison({"naive": naive, "smart": smart})
    print("\n✅ 两种策略的生成结果完全一致")


if __name__ == "__main__":
    main()
