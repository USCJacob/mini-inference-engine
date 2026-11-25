"""
在 chunked_scheduler 的基础上换成 PagedAttention。

和之前相比只多了一件事：调度时要问 BlockManager "块够不够"。
这是调度器第一次有了资源约束。

两个调度策略可以切换（smart_policy=False / True），用 bench_scheduler.py 对比指标：
    choose_victim  死锁时抢占谁
    can_admit      什么时候接纳新请求
"""
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from . import chunked_scheduler


@dataclass
class Request(chunked_scheduler.Request):
    # 逻辑块 → 物理块编号。父类里的 kv 字段不再使用，KV 都在 KVPool 里
    block_table: list[int] = field(default_factory=list)

    # ---- 指标记录 ----
    arrival_time: float = 0.0                                # 请求到达的时间
    token_times: list[float] = field(default_factory=list)   # 每个输出 token 生成的时间
    finish_step: int = 0                                     # 在第几轮完成
    num_preempted: int = 0                                   # 被抢占了几次
    num_recomputed: int = 0                                  # 因为抢占丢掉、要重算的 token 数


def schedule(running, token_budget, block_manager):
    ordered = sorted(running, key=lambda r: not r.is_decoding)   # decode 优先

    plan = []
    for req in ordered:
        if token_budget == 0:
            break
        n = min(req.num_pending, token_budget)

        # TODO(6): 如果块不够（block_manager.can_allocate），这一轮跳过这个请求；
        #          够的话先 block_manager.allocate，再放进 plan
        if not block_manager.can_allocate(req, n):
            continue

        block_manager.allocate(req, n)
        plan.append((req, n))
        token_budget -= n
    return plan


def preempt(req, block_manager):
    """
    抢占（recompute 方式）：收回这个请求的全部块，以后重新算。

    想一想：已经生成的 output_ids 要不要丢掉？
    提示：req.tokens = prompt + output_ids，num_pending = len(tokens) - num_computed。
    """
    req.num_preempted += 1
    req.num_recomputed += req.num_computed   # 这些 KV 白算了

    # TODO(7): 两行代码就够
    block_manager.free(req)
    req.num_computed = 0


def choose_victim(running, smart=False):
    """死锁时，从 running 里选一个请求来抢占。"""
    if not smart:
        return running[-1]      # 原来的做法：最后加入的那个

    # TODO(8): 更好的选择。两条规则：
    #   1. 没占块的请求（block_table 为空）抢占了也释放不出空间，不能选
    #   2. 剩下的里面，选"抢占代价最小"的——哪个字段代表丢掉后要重算多少？
    #   如果没有任何可选的请求，返回 None
    min_val, min_req = float("inf"), None
    for req in running:
        if not req.block_table:
            continue
        if req.num_computed < min_val:
            min_val, min_req = req.num_computed, req
    return min_req
        
        


def can_admit(req, block_manager, smart=False, watermark=1):
    """等待队列最前面的请求，现在能不能放进 running？"""
    if not smart:
        return True             # 原来的做法：有空位就接纳，不管块够不够

    # TODO(9): 只有空闲块足够放下它所有待算的 token，并且还能剩下 watermark 块
    #          给正在 decode 的请求用，才接纳。
    #   提示：block_manager.blocks_needed(req, n) 已经帮你算好了"需要几块"
    needed = block_manager.blocks_needed(req, req.num_pending)
    if needed + watermark > block_manager.num_free:
        return False
    return True



@torch.inference_mode()
def model_step(model, plan, kv_pool):
    input_ids, positions, seq_lens = [], [], []
    for req, n in plan:
        start = req.num_computed
        input_ids += req.tokens[start:start + n]
        positions += range(start, start + n)
        seq_lens.append(n)

    logits = model(
        torch.tensor(input_ids),
        torch.tensor(positions),
        seq_lens,
        [req.block_table for req, _ in plan],
        kv_pool,
    )

    now = time.perf_counter()
    for row, (req, n) in enumerate(plan):
        req.num_computed += n
        if req.num_pending == 0:
            req.output_ids.append(logits[row].argmax().item())
            req.token_times.append(now)


def run_scheduler(model, requests, kv_pool, block_manager,
                  token_budget=8, max_running=4, verbose=True, smart_policy=False):
    start_time = time.perf_counter()
    for req in requests:
        req.arrival_time = start_time   # 简化：所有请求同时到达

    waiting = deque(r for r in requests if r.max_new_tokens > 0)
    running = []
    step = 0

    while waiting or running:
        step += 1

        # running 为空时无论如何都接纳一个，否则会永远卡住
        while waiting and len(running) < max_running and (
            not running or can_admit(waiting[0], block_manager, smart_policy)
        ):
            running.append(waiting.popleft())

        plan = schedule(running, token_budget, block_manager)
        while not plan:
            # 所有请求都在等块，但没有请求能结束来释放块 → 死锁。
            # 解法：抢占一个请求，把它的块让出来，放回等待队列最前面。
            victim = choose_victim(running, smart_policy)
            if victim is None:
                raise RuntimeError("没有可以抢占的请求")
            running.remove(victim)
            if not running:
                raise RuntimeError("单个请求就超过了 KV cache 的总容量")
            if verbose:
                print(f"轮次 {step:>2}  ⚠️ 块不够，抢占 {victim.name}"
                      f"（占 {len(victim.block_table)} 块，丢掉 {victim.num_computed} 个 token 的 KV）")
            preempt(victim, block_manager)
            waiting.appendleft(victim)
            plan = schedule(running, token_budget, block_manager)

        if verbose:
            scheduled = {req.name for req, _ in plan}
            idle = [r.name for r in running if r.name not in scheduled]
            print(f"轮次 {step:>2}  "
                  + "  ".join(chunked_scheduler.describe(r, n) for r, n in plan)
                  + f"  | 空闲块={block_manager.num_free:>2}"
                  + (f"  等待={idle}" if idle else ""))

        model_step(model, plan, kv_pool)

        for req in running:
            if req.finished:
                req.finish_step = step
                block_manager.free(req)   # 块还回去，别的请求就能用了
        running = [r for r in running if not r.finished]

    return requests
