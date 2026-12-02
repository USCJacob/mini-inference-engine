"""bench/ 下各个实验脚本共用的小工具。"""
import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 让脚本能 import engine / model

from engine import EngineConfig, LLMEngine, Request   # noqa: E402
from model.gpt2 import GPT2                           # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def pick_device(name=None):
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    """
    等 GPU 把之前排队的活全部干完。
    GPU 是异步的：Python 这边调用 a @ b 只是把任务"丢进队列"就立刻返回了。
    不 sync 就计时，测到的只是"丢任务"花的时间，不是 GPU 真正算的时间。
    """
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device) == "mps":
        torch.mps.synchronize()


def timeit(fn, device, warmup=3, iters=10):
    """fn 平均耗时（秒）。先预热：第一次调用要编译 kernel、分配显存，会特别慢。"""
    for _ in range(warmup):
        fn()
    sync(device)
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    return (time.perf_counter() - t) / iters


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--device", default=None, help="cuda / mps / cpu，默认自动选")
    p.add_argument("--dtype", default="fp16", choices=DTYPES)
    p.add_argument("--model", default="openai-community/gpt2-xl",
                   help="任何 GPT-2 系列都行：distilbert/distilgpt2、openai-community/gpt2(-medium/-large/-xl)")
    return p


def load_model(args):
    device = pick_device(args.device)
    model = GPT2.from_pretrained(args.model, device=device, dtype=DTYPES[args.dtype])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型 {args.model}：{n_params / 1e6:.0f}M 参数，{model.num_layers} 层，"
          f"device={device}，dtype={args.dtype}")
    return model, device


def random_requests(num, prompt_len, max_new_tokens, seed=0):
    """随机 token 当 prompt：长度可控，不用关心内容（测速度不需要有意义的文本）。"""
    rng = random.Random(seed)
    return [Request(f"R{i}", [rng.randrange(50257) for _ in range(prompt_len)], max_new_tokens)
            for i in range(num)]


def blocks_for(num_requests, prompt_len, max_new_tokens, block_size):
    """让所有请求同时放得下需要多少块（+1 是 watermark）。"""
    per_req = -(-(prompt_len + max_new_tokens) // block_size)
    return num_requests * per_req + 1


def run_engine(model, device, requests, config):
    engine = LLMEngine(model, config)
    sync(device)
    t = time.perf_counter()
    engine.generate(requests)
    sync(device)
    return engine, time.perf_counter() - t


__all__ = ["EngineConfig", "LLMEngine", "Request", "GPT2", "DTYPES", "pick_device", "sync",
           "timeit", "parser", "load_model", "random_requests", "blocks_for", "run_engine"]
