"""
E3：Roofline。同一个矩阵乘，token 数 N 从 1 涨到 8192，GPU 的效率怎么变？

    python bench/e3_roofline.py                 # 默认 gpt2-xl 的 MLP 尺寸 [N,1600] @ [1600,6400]

计算强度（arithmetic intensity）= 算了多少 FLOP / 搬了多少字节
  N 小（decode）：权重 1600×6400 要整个从显存读一遍，却只算 N 行 → 强度低，卡在"搬数据"
  N 大（prefill）：同一份权重被 N 行复用 → 强度高，卡在"算"
"""
import csv
from pathlib import Path

import torch

from common import DTYPES, parser, pick_device, timeit

p = parser(__doc__)
p.add_argument("--k", type=int, default=1600)
p.add_argument("--m", type=int, default=6400)
args = p.parse_args()
device, dtype = pick_device(args.device), DTYPES[args.dtype]
elt = torch.tensor([], dtype=dtype).element_size()

# 1. 显存带宽：拷一个大张量（读一遍 + 写一遍）
size = 256 * 2**20 if device != "cpu" else 64 * 2**20
src = torch.empty(size, dtype=torch.uint8, device=device)
dst = torch.empty_like(src)
t = timeit(lambda: dst.copy_(src), device)
bandwidth = 2 * size / t / 1e9
print(f"device={device}，dtype={args.dtype}，实测显存带宽 ≈ {bandwidth:.0f} GB/s\n")

# 2. 矩阵乘扫描
W = torch.randn(args.k, args.m, device=device, dtype=dtype)
rows = []
print(f"{'N':>6} {'耗时 (us)':>10} {'TFLOPS':>8} {'强度 FLOP/B':>12} {'带宽 GB/s':>10}")
for N in [2**i for i in range(14)]:
    x = torch.randn(N, args.k, device=device, dtype=dtype)
    t = timeit(lambda: x @ W, device, warmup=5, iters=20)
    flops = 2 * N * args.k * args.m
    nbytes = (N * args.k + args.k * args.m + N * args.m) * elt
    row = dict(N=N, us=1e6 * t, tflops=flops / t / 1e12, intensity=flops / nbytes, gbps=nbytes / t / 1e9)
    rows.append(row)
    print(f"{N:>6} {row['us']:>10.1f} {row['tflops']:>8.2f} {row['intensity']:>12.1f} {row['gbps']:>10.0f}")

peak = max(r["tflops"] for r in rows)
knee = peak * 1e12 / (bandwidth * 1e9)
print(f"\n实测峰值 ≈ {peak:.1f} TFLOPS；拐点强度 ≈ 峰值 / 带宽 = {knee:.0f} FLOP/B")
print("强度低于拐点 → memory-bound（多加几行几乎不花时间）；高于拐点 → compute-bound（时间随 N 线性涨）")

out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)
name = f"roofline_{device}_{args.dtype}"
with open(out / f"{name}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print(f"\n结果：results/{name}.csv（装了 matplotlib 会顺便画图）")
else:
    xs = [r["intensity"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(xs, [r["tflops"] for r in rows], "o-", label="measured x @ W")
    roof = [min(peak, bandwidth * 1e9 * i / 1e12) for i in xs]
    ax.loglog(xs, roof, "--", color="gray", label="roofline: min(peak, bandwidth × intensity)")
    for r in rows:
        ax.annotate(f"N={r['N']}", (r["intensity"], r["tflops"]), fontsize=7,
                    textcoords="offset points", xytext=(4, -10))
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("TFLOPS")
    ax.set_title(f"roofline — {device} {args.dtype}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    print(f"\n结果：results/{name}.csv 和 results/{name}.png")
