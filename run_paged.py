# run_paged.py
"""
PagedAttention 演示：故意把 KV cache 设得很小，观察请求等块、抢占、释放的过程。
先把 engine/block_manager.py 和 engine/paged_scheduler.py 里的 TODO 填完，
用 pytest tests/test_paged.py -v 全部通过后再运行这个脚本。
"""
from transformers import AutoTokenizer

from engine.block_manager import BlockManager, KVPool
from engine.paged_scheduler import Request, run_scheduler
from model.gpt2_paged import PagedGPT2

MODEL_ID = "distilbert/distilgpt2"
BLOCK_SIZE = 4
NUM_BLOCKS = 9          # 9 块 × 4 = 最多同时存 36 个 token，改大改小试试
PROMPTS = {
    "A": "Hello, my name is",
    "B": "The history of the Roman Empire is long and complicated. "
         "It began when a small city on the Tiber river",
    "C": "I like",
    "D": "Once upon a time",
}


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = PagedGPT2.from_pretrained(MODEL_ID)
    attn = model.h[0].attn

    pool = KVPool(len(model.h), NUM_BLOCKS, BLOCK_SIZE, attn.num_heads, attn.head_dim)
    block_manager = BlockManager(NUM_BLOCKS, BLOCK_SIZE)

    requests = [Request(name, tokenizer(p).input_ids, 8) for name, p in PROMPTS.items()]
    print(f"KV cache: {NUM_BLOCKS} 块 × {BLOCK_SIZE} token；"
          + "，".join(f"{r.name} 需要 {len(r.prompt_ids) + 8} 个 token" for r in requests)
          + "\n")

    run_scheduler(model, requests, pool, block_manager, token_budget=8, max_running=3)

    print()
    for req in requests:
        print(f"{req.name}: {PROMPTS[req.name][:30]!r:>34} → {tokenizer.decode(req.output_ids)!r}")


if __name__ == "__main__":
    main()
