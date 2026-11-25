"""
PagedAttention 练习的测试。按顺序填 TODO，一个个跑通：

    pytest tests/test_paged.py -v                     # 全部
    pytest tests/test_paged.py -v -k blocks_needed    # 只跑某一个
"""
from types import SimpleNamespace

import pytest
import torch

from engine.block_manager import BlockManager, KVPool


def fake_req(num_computed=0, block_table=None):
    return SimpleNamespace(num_computed=num_computed, block_table=block_table or [])


# ---------- TODO(1) ----------
def test_blocks_needed():
    bm = BlockManager(num_blocks=10, block_size=4)
    assert bm.blocks_needed(fake_req(0, []), 1) == 1
    assert bm.blocks_needed(fake_req(0, []), 4) == 1
    assert bm.blocks_needed(fake_req(0, []), 5) == 2
    assert bm.blocks_needed(fake_req(5, [0, 1]), 3) == 0   # 正好填满第 2 块
    assert bm.blocks_needed(fake_req(5, [0, 1]), 4) == 1
    assert bm.blocks_needed(fake_req(8, [0, 1]), 1) == 1   # 两块都满了


# ---------- TODO(2)(3) ----------
def test_allocate_and_free():
    bm = BlockManager(num_blocks=4, block_size=4)
    req = fake_req()

    bm.allocate(req, 5)                     # 5 个 token → 2 块
    assert len(req.block_table) == 2
    assert bm.num_free == 2

    req.num_computed = 5
    bm.allocate(req, 3)                     # 共 8 个，不需要新块
    assert len(req.block_table) == 2

    req.num_computed = 8
    bm.allocate(req, 1)                     # 第 9 个 → 第 3 块
    assert len(req.block_table) == 3
    assert bm.num_free == 1
    assert len(set(req.block_table)) == 3   # 不能重复分配同一块

    bm.free(req)
    assert req.block_table == []
    assert bm.num_free == 4


# ---------- TODO(4)(5) ----------
def test_pool_write_then_read():
    torch.manual_seed(0)
    pool = KVPool(num_layers=2, num_blocks=5, block_size=4, num_heads=2, head_dim=3)
    block_table = [3, 0]                    # 故意不连续，而且倒序
    k = torch.randn(6, 2, 3)
    v = torch.randn(6, 2, 3)

    # 分两次写：先 0~3，再 4~5（模拟 prefill 一块 + 后续）
    pool.write(1, block_table, torch.arange(0, 4), k[:4], v[:4])
    pool.write(1, block_table, torch.arange(4, 6), k[4:], v[4:])

    got_k, got_v = pool.read(1, block_table, 6)
    assert got_k.shape == (6, 2, 3)
    torch.testing.assert_close(got_k, k)
    torch.testing.assert_close(got_v, v)

    # 位置 5 应该在物理块 0、偏移 1
    torch.testing.assert_close(pool.k[1][0, 1], k[5])
    # 其他层不应该被写
    assert pool.k[0].abs().sum() == 0


# ---------- TODO(6)，端到端 ----------
@pytest.fixture(scope="module")
def setup():
    from transformers import AutoTokenizer
    from model.gpt2_paged import PagedGPT2

    tokenizer = AutoTokenizer.from_pretrained("distilbert/distilgpt2")
    model = PagedGPT2.from_pretrained("distilbert/distilgpt2")
    prompts = ["Hello, my name is",
               "The history of the Roman Empire is long and complicated. "
               "It began when a small city on the Tiber river",
               "I like", "Once upon a time"]
    return model, tokenizer, prompts


def run_paged(model, tokenizer, prompts, num_blocks, token_budget):
    from engine.paged_scheduler import Request, run_scheduler

    cfg_layers, attn = len(model.h), model.h[0].attn
    pool = KVPool(cfg_layers, num_blocks, 4, attn.num_heads, attn.head_dim)
    bm = BlockManager(num_blocks, 4)
    reqs = [Request(str(i), tokenizer(p).input_ids, 8) for i, p in enumerate(prompts)]
    run_scheduler(model, reqs, pool, bm, token_budget=token_budget, verbose=False)
    assert bm.num_free == num_blocks, "请求结束后块没有全部还回去"
    return [r.output_ids for r in reqs]


def reference(model, tokenizer, prompts):
    """用上一版（非 paged）的调度器，每个请求单独跑，作为标准答案。"""
    from engine.chunked_scheduler import Request, run_scheduler
    from model.gpt2 import GPT2

    plain = GPT2.from_pretrained("distilbert/distilgpt2")
    out = []
    for p in prompts:
        req = Request("x", tokenizer(p).input_ids, 8)
        run_scheduler(plain, [req], token_budget=10**9, verbose=False)
        out.append(req.output_ids)
    return out


@pytest.mark.parametrize("token_budget", [1, 5, 8, 10**9])
def test_paged_matches_reference(setup, token_budget):
    model, tokenizer, prompts = setup
    expected = reference(model, tokenizer, prompts)
    assert run_paged(model, tokenizer, prompts, 64, token_budget) == expected


# ---------- TODO(7)，抢占 ----------
def test_small_pool_still_correct(setup):
    """块很少时会发生抢占，被抢占的请求重算之后，结果仍然必须正确。"""
    model, tokenizer, prompts = setup
    expected = reference(model, tokenizer, prompts)
    assert run_paged(model, tokenizer, prompts, 9, 8) == expected
