"""
推理引擎主循环：continuous batching + chunked prefill + PagedAttention + 抢占 + prefix caching。

每一轮：
    1. 接纳：把等待队列里的请求放进 running（can_admit 决定能不能放），
             先查 prefix cache，命中的部分不用算
    2. 调度：按 token 预算决定每个请求这一轮算几个 token，并申请好 KV 块
             块不够、谁都动不了 → 抢占一个请求（choose_victim 决定抢谁）
    3. 执行：所有请求本轮的 token 压平，只调用一次模型
    4. 收尾：新写满的块登记进 prefix cache；完成的请求释放块
"""
import time
from collections import deque
from dataclasses import dataclass

import torch
from torch.profiler import record_function   # 只是给 profiler trace 打标签，平时几乎没有开销

from .block_manager import BlockManager, KVPool


@dataclass
class EngineConfig:
    num_blocks: int = 64       # KV cache 一共多少块
    block_size: int = 4        # 每块放几个 token
    token_budget: int = 8      # 每轮最多算多少个 token（chunked prefill 的块大小上限）
    max_running: int = 4       # 最多同时运行几个请求
    watermark: int = 1         # 接纳新请求时，给正在 decode 的请求预留几块
    smart_policy: bool = True  # False = 最朴素的接纳/抢占策略，用来对比
    enable_prefix_cache: bool = False   # 相同前缀的 KV 块在请求之间共用


# ---------------- 调度策略 ----------------

def choose_victim(running, smart=True):
    """死锁时，从 running 里选一个请求来抢占。返回 None 表示没有可抢占的。"""
    if not smart:
        return running[-1]                                   # 最后加入的那个
    holders = [r for r in running if r.block_table]          # 没占块的抢了也没用
    return min(holders, key=lambda r: r.num_computed) if holders else None   # 丢掉的最少


def can_admit(req, block_manager, smart=True, watermark=1):
    """等待队列最前面的请求，现在能不能放进 running？"""
    if not smart:
        return True                                          # 有空位就接纳
    need = block_manager.blocks_needed(req, req.num_pending)
    return need + watermark <= block_manager.num_free


# ---------------- 引擎 ----------------

class LLMEngine:
    def __init__(self, model, config=None):
        self.model = model
        self.config = config or EngineConfig()
        self.block_manager = BlockManager(self.config.num_blocks, self.config.block_size,
                                          self.config.enable_prefix_cache)
        self.kv_pool = KVPool.for_model(model, self.config.num_blocks, self.config.block_size)

    def generate(self, requests, verbose=False):
        """跑完所有请求（greedy 解码），结果写在每个 req.output_ids 里。"""
        start_time = time.perf_counter()
        for req in requests:
            req.arrival_time = start_time        # 简化：所有请求同时到达

        waiting = deque(r for r in requests if r.max_new_tokens > 0)
        running = []
        step = 0

        while waiting or running:
            step += 1
            with record_function("schedule"):
                self._admit(waiting, running, step, verbose)
                plan = self._schedule(running)
                while not plan:
                    self._preempt_one(waiting, running, step, verbose)
                    plan = self._schedule(running)

            if verbose:
                self._log(step, plan, running)
            self._execute(plan)

            for req in running:
                if req.finished:
                    req.finish_step = step
                    self.block_manager.free(req)
            running = [r for r in running if not r.finished]

        return requests

    def _admit(self, waiting, running, step, verbose):
        cfg = self.config
        while waiting and len(running) < cfg.max_running and (
            # running 为空时无论如何接纳一个，否则会永远卡住
            not running or can_admit(waiting[0], self.block_manager, cfg.smart_policy, cfg.watermark)
        ):
            req = waiting.popleft()
            hit = self.block_manager.match_prefix(req)
            req.num_cached += hit
            if verbose and hit:
                print(f"轮次 {step:>2}  ✨ {req.name} 命中 prefix cache {hit} 个 token"
                      f"（共 {req.num_tokens} 个）")
            running.append(req)

    def _schedule(self, running):
        """返回 [(req, 本轮算几个 token)]，并为它们申请好块。"""
        budget = self.config.token_budget
        plan = []
        for req in sorted(running, key=lambda r: not r.is_decoding):   # decode 优先
            if budget == 0:
                break
            n = min(req.num_pending, budget)      # 长 prompt 在这里被切块
            if not self.block_manager.can_allocate(req, n):
                continue                          # 块不够，这一轮先跳过
            self.block_manager.allocate(req, n)
            plan.append((req, n))
            budget -= n
        return plan

    def _preempt_one(self, waiting, running, step, verbose):
        """
        recompute 式抢占：收回块、num_computed 归零，放回等待队列最前面。
        output_ids 保留——下次调度时 prompt + 已生成的输出会被当成一段长 prefill 重算。
        """
        victim = choose_victim(running, self.config.smart_policy)
        if victim is None:
            raise RuntimeError("没有可以抢占的请求")
        running.remove(victim)
        if not running:
            raise RuntimeError("单个请求就超过了 KV cache 的总容量")
        if verbose:
            print(f"轮次 {step:>2}  ⚠️ 块不够，抢占 {victim.name}"
                  f"（占 {len(victim.block_table)} 块，丢掉 {victim.num_computed} 个 token 的 KV）")

        victim.num_preempted += 1
        victim.num_recomputed += victim.num_computed
        self.block_manager.free(victim)
        victim.num_computed = 0
        waiting.appendleft(victim)

    def _execute(self, plan):
        """把本轮所有请求的 token 压平，只调用一次模型。"""
        input_ids, positions, seq_lens = [], [], []
        for req, n in plan:
            input_ids += req.pending_tokens(n)
            positions += range(req.num_computed, req.num_computed + n)
            seq_lens.append(n)

        device = self.model.device
        with record_function("model_forward"):
            logits = self.model(
                torch.tensor(input_ids, device=device), torch.tensor(positions, device=device),
                seq_lens, [req.block_table for req, _ in plan], self.kv_pool,
            )

        now = time.perf_counter()
        for row, (req, n) in enumerate(plan):
            req.num_computed += n
            req.num_scheduled += n
            self.block_manager.cache_full_blocks(req)   # num_computed 刚推进，可能有块刚被写满
            # cache 追上全部 token（decode，或 prefill 最后一块）时 logits 才是"下一个 token"
            # 的预测；prefill 中间块的直接丢掉
            if req.num_pending == 0:
                req.output_ids.append(logits[row].argmax().item())
                req.token_times.append(now)

    def _log(self, step, plan, running):
        def describe(req, n):
            if req.is_decoding:
                return f"{req.name}:decode"
            return f"{req.name}:prefill[{req.num_computed}:{req.num_computed + n}]"

        scheduled = {req.name for req, _ in plan}
        idle = [r.name for r in running if r.name not in scheduled]
        print(f"轮次 {step:>2}  " + "  ".join(describe(r, n) for r, n in plan)
              + f"  | 空闲块={self.block_manager.num_free:>2}"
              + (f"  等待={idle}" if idle else ""))
