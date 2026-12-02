# GPU 实验指南

目标：亲眼看到"推理为什么慢、慢在哪、每个优化在解决什么问题"。
所有脚本都在 Mac（MPS）上跑通过，租卡后只用来跑实验，不用在付费机器上调 bug。

## 0. 租卡和环境

**选卡**：一张 RTX 4090 或 A100 就够。要能 SSH 登录（vast.ai / RunPod / Lambda 都行），
选预装 PyTorch + CUDA 的镜像。不用的时候**关机**，按小时计费。

```bash
# 本地：把代码推上去（或者 rsync / scp 整个目录）
git push

# GPU 机器上
git clone <你的仓库地址> && cd mini-inference-engine
pip install -r requirements.txt
nvidia-smi                      # 看一眼卡和显存
TEST_DEVICE=cuda pytest -q      # 36 个测试必须全过，再开始做实验
```

第一次跑 gpt2-xl 会下载约 6 GB 权重，提前下好：

```bash
python -c "from transformers import AutoModelForCausalLM as M; M.from_pretrained('openai-community/gpt2-xl')"
```

产物都放在 `traces/`（profiler 时间线）和 `results/`（CSV、图），已加进 .gitignore。
用 `scp -r <机器>:mini-inference-engine/results .` 拉回本地看。

---

## E1. 搬上 GPU：先确认"对"，再看"快"

```bash
python bench/e1_check.py
```

**看什么**
- `[1]`：同样 20 次矩阵乘，不 sync 和 sync 后测到的时间差多少倍？
- `[2]`：fp16 / bf16 和 HF fp32 的输出还一样吗？哪里开始分叉？
- `[3]`：distilgpt2 在 GPU 上比 CPU 快多少？

**想一想**
- 为什么 GPU 计时一定要 `torch.cuda.synchronize()`？
- fp16 只有大约 3 位有效数字。为什么输出偶尔分叉也"不算错"？
- 打开 `engine/engine.py` 的 `_execute`：`now = time.perf_counter()` 记的是 token 生成时间，
  在 GPU 上它记早了吗？早了多少？（提示：它在 `.item()` 之前还是之后？）

> Mac 上的参考：不 sync 8.5 ms vs sync 后 721 ms；distilgpt2 在 MPS 上比 CPU **慢** 3～5 倍。

---

## E2. Profiling：GPU 到底在忙还是在等

```bash
python bench/e2_profile.py --model distilbert/distilgpt2
python bench/e2_profile.py                                   # gpt2-xl
python bench/e2_profile.py --num-requests 32                 # 请求多了会怎样
```

把 `traces/*.json` 拉回本地，拖进 https://ui.perfetto.dev 。

**看什么**
- 时间线上 CPU 那一行和 GPU（stream）那一行：GPU 有多少时间是空着的？
- `schedule` / `model_forward` / `attention_loop` 各占多少？
- 终端里的"可疑计数"：`.item()` 多少次？CPU→GPU 拷贝多少次？和"层数 × 请求数 × 轮数"对得上吗？

**动手改**（每改一处，重跑一次，对比 trace 和每轮耗时）
1. `model/gpt2.py` 里的 `positions[start].item()`：
   每层每个请求都要等一次 GPU。这个数其实 CPU 上早就知道了（就是 `req.num_computed`），怎么直接传进来？
2. `engine/block_manager.py` 里的 `torch.tensor(block_table, device=...)`：
   每层读一次、写一次，都要拷一遍。能不能每轮只拷一次，所有层共用？
3. `engine/engine.py` 里每个请求单独 `logits[row].argmax().item()`：
   改成整批 `logits.argmax(-1).tolist()`，一次就够了。

改完要跑 `TEST_DEVICE=cuda pytest -q`，结果必须还是对的。

**想一想**
- distilgpt2 和 gpt2-xl 的 trace 有什么不同？小模型的瓶颈在哪？
- 请求数从 8 涨到 32，`attention_loop` 的占比怎么变？为什么？（这就是 E5 要解决的）

---

## E3. Roofline：memory-bound vs compute-bound

```bash
python bench/e3_roofline.py                        # gpt2-xl MLP：[N,1600] @ [1600,6400]
python bench/e3_roofline.py --dtype fp32           # 对比 fp32
```

**看什么**
- N 从 1 到 64，耗时变了多少？N 从 1024 到 8192 呢？
- 拐点在哪个 N？和"实测峰值 / 实测带宽"算出来的拐点强度对得上吗？
- 和官方标称值比：你这张卡的标称带宽、fp16 算力是多少，实测达到了几成？

**想一想**
- decode 时每个请求只贡献 1 个 token。batch 里 1 个请求和 32 个请求，矩阵乘的耗时差多少？
  → 这就是 continuous batching 能大幅提高吞吐量的硬件原因。
- chunked prefill 的 `token_budget` 设多大比较合适？和拐点有什么关系？

> Mac（MPS fp16）参考：带宽约 181 GB/s，峰值约 4 TFLOPS；N=1～16 的耗时几乎不变。

---

## E4. 在 GPU 上扫引擎参数

```bash
python bench/e4_sweep.py --param max_running  --values 1,2,4,8,16,32,64
python bench/e4_sweep.py --param token_budget --values 64,128,256,512,1024,2048 --max-new-tokens 32
python bench/e4_sweep.py --param num_blocks   --values 300,600,1200 --num-requests 64
```

**看什么**
- `max_running`：吞吐量随 batch 怎么涨？什么时候涨不动了？TPOT 付出了多少代价？
- `token_budget`：TTFT 和 TPOT 之间怎么取舍？（预算大 → prefill 快，但会卡住正在 decode 的请求）
- `num_blocks`：显存给少了，抢占和重算从什么时候开始变多？
- 输出里的 `KV GB`：gpt2-xl 每个 token 的 KV 占多少字节？自己手算一遍：2 × 层数 × 头数 × head_dim × 2 字节

**想一想**
- 吞吐量涨不动，是因为 GPU 算满了，还是 CPU（Python 循环）跟不上了？用 E2 的 profiler 验证。

---

## E5（进阶）. Attention 去掉 Python 循环

现在的 attention 每层都要对每个请求单独循环一次。思路：
- `pip install flash-attn`，用 `flash_attn_with_kvcache`：它直接接收 `block_table`，就是现成的 paged attention
- 或者自己用 Triton 写一个 decode 阶段的 paged attention kernel

和现在的实现比：同样 64 个请求，每轮耗时差多少？

## E6（进阶）. CUDA Graph

小 batch decode 的瓶颈在 kernel 启动开销。把一轮 decode 的所有 kernel 录成一个 CUDA Graph，之后一次性重放。
要求输入形状固定 → 把 batch 补齐到 1、2、4、8… 几档尺寸（vLLM 就是这么做的）。前提是先完成 E5。

---

## 记录模板

每个实验记三样东西就够了，以后回头看最有用：

```
E? ：<一句话的问题>
数据：<关键数字 / 图>
结论：<为什么会这样>
```
