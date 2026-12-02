"""
一个生成请求的全部状态。

核心只有两样：
    tokens       = prompt + 已生成的输出
    num_computed = 已经写进 KV cache 的 token 数

prefill 和 decode 不用区分：每一轮只问"还有几个 token 没算进 cache"（num_pending）。
prefill 时可能很多（会被切块），decode 时恒为 1，被抢占后又会变多（重算）。
"""
from dataclasses import dataclass, field


@dataclass
class Request:
    name: str
    prompt_ids: list[int]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    num_computed: int = 0                                  # 已经写进 KV cache 的 token 数
    block_table: list[int] = field(default_factory=list)   # 逻辑块 → 物理块编号

    # ---- 指标记录，见 engine/metrics.py ----
    arrival_time: float = 0.0
    token_times: list[float] = field(default_factory=list)  # 每个输出 token 生成的时间
    finish_step: int = 0                                    # 在第几轮完成
    num_preempted: int = 0                                  # 被抢占了几次
    num_recomputed: int = 0                                 # 因为抢占丢掉、要重算的 token 数
    num_scheduled: int = 0                                  # 一共送进模型算了多少 token（含重算）
    num_cached: int = 0                                     # 有多少 token 直接从 prefix cache 命中

    @property
    def token_ids(self):
        return self.prompt_ids + self.output_ids

    @property
    def num_tokens(self):
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def num_pending(self):
        """还没算进 cache 的 token 数。"""
        return self.num_tokens - self.num_computed

    @property
    def is_decoding(self):
        return self.num_computed >= len(self.prompt_ids)

    @property
    def finished(self):
        return len(self.output_ids) >= self.max_new_tokens

    def pending_tokens(self, n):
        """接下来要算的 n 个 token（可能跨越 prompt 和已生成的输出）。"""
        return self.token_ids[self.num_computed:self.num_computed + n]


def make_requests(tokenizer, prompts, max_new_tokens):
    """按顺序给请求起名 A, B, C...，名字顺序就是到达顺序。"""
    return [Request(chr(ord("A") + i), tokenizer(p).input_ids, max_new_tokens)
            for i, p in enumerate(prompts)]
