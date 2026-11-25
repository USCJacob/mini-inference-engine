# run_chunked.py
"""
用自己的 GPT-2 + chunked prefill 调度器生成文本，并做两项正确性检查：
  1. 自己的模型和 HF 的 logits 一致
  2. 放进调度器（任意 token_budget）的输出 == 每个请求单独 greedy 生成的输出
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.chunked_scheduler import Request, run_scheduler
from model.gpt2 import GPT2

MODEL_ID = "distilbert/distilgpt2"
PROMPTS = {
    "A": "Hello, my name is",
    "B": "The history of the Roman Empire is long and complicated. "
         "It began when a small city on the Tiber river",   # 长 prompt，会被切块
    "C": "I like",
    "D": "Once upon a time",
    "E": "The best way to learn programming is",
}
MAX_NEW_TOKENS = 8


def make_requests(tokenizer):
    return [Request(name, tokenizer(p).input_ids, MAX_NEW_TOKENS)
            for name, p in PROMPTS.items()]


@torch.inference_mode()
def check_logits(model, hf, tokenizer):
    ids = torch.tensor(tokenizer(PROMPTS["B"]).input_ids)
    ours, _ = model(ids, torch.arange(len(ids)), [len(ids)], [None])
    ref = hf(ids[None]).logits[0, -1]
    diff = (ours[0] - ref).abs().max().item()
    print(f"[检查1] 和 HF 的 logits 最大误差: {diff:.2e}")
    assert diff < 1e-3


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()
    model = GPT2.from_pretrained(MODEL_ID)

    check_logits(model, hf, tokenizer)

    # 参考答案：每个请求单独跑，预算无限大（不切块、不和别人拼 batch）
    expected = {}
    for req in make_requests(tokenizer):
        run_scheduler(model, [req], token_budget=10**9, verbose=False)
        expected[req.name] = req.output_ids

    print("\n=== token_budget=8, max_running=3 的调度过程 ===")
    requests = run_scheduler(model, make_requests(tokenizer),
                             token_budget=8, max_running=3)

    print("\n=== 生成结果 ===")
    for req in requests:
        same = req.output_ids == expected[req.name]
        print(f"{req.name} {'✅' if same else '❌'} "
              f"{PROMPTS[req.name][:30]!r:>34} → "
              f"{tokenizer.decode(req.output_ids)!r}")

    for budget in (1, 3, 5, 16):
        reqs = run_scheduler(model, make_requests(tokenizer),
                             token_budget=budget, verbose=False)
        assert all(r.output_ids == expected[r.name] for r in reqs), budget
    print("\n[检查2] token_budget = 1/3/5/8/16 时，输出都和单独生成一致 ✅")


if __name__ == "__main__":
    main()
