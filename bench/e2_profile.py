"""
E2：用 torch.profiler 看引擎跑的时候，CPU 和 GPU 各自在干什么。

    python bench/e2_profile.py                                  # gpt2-xl，8 个请求
    python bench/e2_profile.py --model distilbert/distilgpt2    # 小模型对比

输出：
  1. 终端里一张表：耗时最多的算子
  2. 几个"可疑计数"：同步了几次、CPU→GPU 拷了几次
  3. traces/*.json：下载到本地，拖进 https://ui.perfetto.dev 看时间线
"""
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from common import EngineConfig, blocks_for, load_model, parser, random_requests, run_engine

p = parser(__doc__)
p.add_argument("--num-requests", type=int, default=8)
p.add_argument("--prompt-len", type=int, default=128)
p.add_argument("--max-new-tokens", type=int, default=16)
args = p.parse_args()

model, device = load_model(args)
config = EngineConfig(
    num_blocks=blocks_for(args.num_requests, args.prompt_len, args.max_new_tokens, 16),
    block_size=16, token_budget=2048, max_running=args.num_requests,
)
make = lambda: random_requests(args.num_requests, args.prompt_len, args.max_new_tokens)   # noqa: E731

run_engine(model, device, make(), config)                      # 预热

activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
with profile(activities=activities) as prof:
    _, secs = run_engine(model, device, make(), config)

steps = args.max_new_tokens        # prefill 1 轮 + decode (max_new_tokens - 1) 轮
print(f"\n{args.num_requests} 个请求 × (prompt {args.prompt_len} + 生成 {args.max_new_tokens})："
      f"{1000 * secs:.0f} ms，约 {steps} 轮，平均每轮 {1000 * secs / steps:.1f} ms")

sort_key = "self_cuda_time_total" if device == "cuda" else "self_cpu_time_total"
print(prof.key_averages().table(sort_by=sort_key, row_limit=15))

events = prof.key_averages()


def count(*names):
    return sum(e.count for e in events if any(n in e.key for n in names))


print("可疑计数（整个 generate 过程）：")
print(f"  .item() / 标量拷回 CPU：{count('aten::_local_scalar_dense'):>6} 次   ← 每次都要等 GPU")
print(f"  CPU→GPU 拷贝 (HtoD)   ：{count('Memcpy HtoD', 'HtoD'):>6} 次")
print(f"  同步等待              ：{count('cudaStreamSynchronize', 'cudaDeviceSynchronize'):>6} 次")
print(f"  attention_loop        ：{count('attention_loop'):>6} 次（每层每轮一次）")

out = Path(__file__).resolve().parent.parent / "traces"
out.mkdir(exist_ok=True)
name = f"{args.model.split('/')[-1]}_{device}_{args.dtype}_bs{args.num_requests}.json"
prof.export_chrome_trace(str(out / name))
print(f"\ntrace 已保存：traces/{name}（拖进 https://ui.perfetto.dev 打开）")
