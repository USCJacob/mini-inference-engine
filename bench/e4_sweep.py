"""
E4：在真实 GPU 上扫引擎参数，看吞吐量 / 延迟怎么变。

    python bench/e4_sweep.py --param max_running --values 1,2,4,8,16,32,64
    python bench/e4_sweep.py --param token_budget --values 64,128,256,512,1024,2048
    python bench/e4_sweep.py --param num_blocks --values 100,200,400,800 --num-requests 32

每个点都是一次完整的 generate；其他参数用下面 BASE 的值。
"""
import csv
from pathlib import Path

from common import EngineConfig, blocks_for, load_model, parser, random_requests, run_engine

from engine.metrics import summarize

p = parser(__doc__)
p.add_argument("--param", required=True, choices=["max_running", "token_budget", "num_blocks", "block_size"])
p.add_argument("--values", required=True, help="逗号分隔，例如 1,2,4,8")
p.add_argument("--num-requests", type=int, default=64)
p.add_argument("--prompt-len", type=int, default=256)
p.add_argument("--max-new-tokens", type=int, default=64)
args = p.parse_args()

model, device = load_model(args)
BASE = dict(
    block_size=16,
    token_budget=2048,
    max_running=args.num_requests,
    num_blocks=blocks_for(args.num_requests, args.prompt_len, args.max_new_tokens, 16),   # 默认够所有请求同时放下
)
make = lambda: random_requests(args.num_requests, args.prompt_len, args.max_new_tokens)   # noqa: E731

run_engine(model, device, random_requests(4, 32, 4), EngineConfig(**{**BASE, "max_running": 4}))   # 预热

print(f"\n{args.num_requests} 个请求，prompt {args.prompt_len}，生成 {args.max_new_tokens}；"
      f"扫 {args.param}，其余 {BASE}\n")
header = f"{args.param:>12} {'吞吐 tok/s':>10} {'平均TTFT ms':>11} {'平均TPOT ms':>11} {'总轮次':>6} {'抢占':>5} {'KV GB':>6}"
print(header)
rows = []
for value in [int(v) for v in args.values.split(",")]:
    config = EngineConfig(**{**BASE, args.param: value})
    try:
        requests = make()
        engine, secs = run_engine(model, device, requests, config)
    except RuntimeError as e:
        print(f"{value:>12} 跑不了：{str(e)[:60]}")
        continue
    m = summarize(requests, secs)
    row = {args.param: value, "throughput": m["吞吐量 (tok/s)"], "ttft_ms": m["平均 TTFT (ms)"],
           "tpot_ms": m["平均 TPOT (ms)"], "rounds": m["总轮次"], "preempt": m["抢占次数"],
           "kv_gb": engine.kv_pool.bytes / 1e9}
    rows.append(row)
    print(f"{value:>12} {row['throughput']:>10.0f} {row['ttft_ms']:>11.0f} {row['tpot_ms']:>11.1f} "
          f"{row['rounds']:>6} {row['preempt']:>5} {row['kv_gb']:>6.2f}")

out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)
name = f"sweep_{args.param}_{args.model.split('/')[-1]}_{device}.csv"
with open(out / name, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(f"\n结果：results/{name}")
