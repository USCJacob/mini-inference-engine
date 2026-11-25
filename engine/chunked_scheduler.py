"""
Continuous batching + chunked prefill，每一轮只调用一次模型。

核心思路（和 vLLM 一样）：prefill 和 decode 不再区分。
每个请求都有一串 tokens = prompt + 已生成的输出，以及 num_computed =
已经写进 KV cache 的 token 数。每一轮只需要决定：
"每个请求这一轮再算几个 token？"

    prefill 中的请求：tokens[num_computed : num_computed + chunk]
    decode 中的请求： tokens[-1:]（上一轮刚生成的那个 token）

所有请求这一轮要算的 token 压平，送进一次 forward。
"""
from collections import deque
from dataclasses import dataclass, field

import torch


@dataclass
class Request:
    name: str
    prompt_ids: list[int]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    num_computed: int = 0      # 已经写进 KV cache 的 token 数
    kv: list | None = None     # 每层的 (K, V)，各为 [1, H, T, D]

    @property
    def tokens(self):
        return self.prompt_ids + self.output_ids

    @property
    def num_pending(self):
        """还没算进 cache 的 token 数：prefill 时可能很多，decode 时恒为 1。"""
        return len(self.tokens) - self.num_computed

    @property
    def is_decoding(self):
        return self.num_computed >= len(self.prompt_ids)

    @property
    def finished(self):
        return len(self.output_ids) >= self.max_new_tokens


def schedule(running, token_budget):
    """决定这一轮每个请求算几个 token，总数不超过 token_budget。"""
    # decode 优先：已经在输出的请求每轮只要 1 个 token，先保证它们流畅
    ordered = sorted(running, key=lambda r: not r.is_decoding)

    plan = []
    for req in ordered:
        if token_budget == 0:
            break
        n = min(req.num_pending, token_budget)   # 长 prompt 在这里被"切块"
        plan.append((req, n))
        token_budget -= n
    return plan


@torch.inference_mode()
def model_step(model, plan):
    """把这一轮所有请求的 token 压平，只调用一次模型。"""
    input_ids, positions, seq_lens = [], [], []
    for req, n in plan:
        start = req.num_computed
        input_ids += req.tokens[start:start + n]
        positions += range(start, start + n)
        seq_lens.append(n)

    logits, new_kvs = model(
        torch.tensor(input_ids),
        torch.tensor(positions),
        seq_lens,
        [req.kv for req, _ in plan],
    )

    for row, (req, n) in enumerate(plan):
        req.kv = new_kvs[row]
        req.num_computed += n

        # 只有 cache 追上了全部 token（prefill 最后一块，或 decode），
        # 这一行的 logits 才是"下一个 token"的预测；prefill 中间块的直接丢掉。
        if req.num_pending == 0:
            req.output_ids.append(logits[row].argmax().item())


def describe(req, n):
    if req.is_decoding:
        return f"{req.name}:decode"
    return f"{req.name}:prefill[{req.num_computed}:{req.num_computed + n}]"


def run_scheduler(model, requests, token_budget=8, max_running=4, verbose=True):
    """
    token_budget: 每轮最多算多少个 token（chunked prefill 的关键参数）
    max_running:  最多同时运行几个请求
    """
    waiting = deque(r for r in requests if r.max_new_tokens > 0)
    running = []
    step = 0

    while waiting or running:
        step += 1

        # 1. 接纳新请求（这里只是放进 running，真正算多少由 schedule 决定）
        while waiting and len(running) < max_running:
            running.append(waiting.popleft())

        # 2. 分配本轮 token 预算
        plan = schedule(running, token_budget)

        if verbose:
            scheduled = {req.name for req, _ in plan}
            idle = [r.name for r in running if r.name not in scheduled]
            print(f"轮次 {step:>2}  " + "  ".join(describe(r, n) for r, n in plan)
                  + (f"  等预算={idle}" if idle else "")
                  + (f"  排队={[r.name for r in waiting]}" if waiting else ""))

        # 3. 一次 forward
        model_step(model, plan)

        # 4. 移除已完成的请求，释放 cache
        for req in running:
            if req.finished:
                req.kv = None
        running = [r for r in running if not r.finished]

    return requests
