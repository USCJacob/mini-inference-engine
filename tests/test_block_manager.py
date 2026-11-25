"""BlockManager 记账和 KVPool 读写的单元测试，不用加载模型。"""
from types import SimpleNamespace

import torch

from engine.block_manager import BlockManager, KVPool


def fake_req(num_computed=0, block_table=None):
    return SimpleNamespace(num_computed=num_computed, block_table=block_table or [])


def test_blocks_needed():
    bm = BlockManager(num_blocks=10, block_size=4)
    assert bm.blocks_needed(fake_req(0, []), 1) == 1
    assert bm.blocks_needed(fake_req(0, []), 4) == 1
    assert bm.blocks_needed(fake_req(0, []), 5) == 2
    assert bm.blocks_needed(fake_req(5, [0, 1]), 3) == 0   # 正好填满第 2 块
    assert bm.blocks_needed(fake_req(5, [0, 1]), 4) == 1
    assert bm.blocks_needed(fake_req(8, [0, 1]), 1) == 1   # 两块都满了


def test_allocate_and_free():
    bm = BlockManager(num_blocks=4, block_size=4)
    req = fake_req()

    bm.allocate(req, 5)                     # 5 个 token → 2 块
    assert len(req.block_table) == 2 and bm.num_free == 2

    req.num_computed = 5
    bm.allocate(req, 3)                     # 共 8 个，不需要新块
    assert len(req.block_table) == 2

    req.num_computed = 8
    bm.allocate(req, 1)                     # 第 9 个 → 第 3 块
    assert len(req.block_table) == 3 and bm.num_free == 1
    assert len(set(req.block_table)) == 3   # 不能重复分配同一块

    bm.free(req)
    assert req.block_table == [] and bm.num_free == 4


def test_pool_write_then_read():
    torch.manual_seed(0)
    pool = KVPool(num_layers=2, num_blocks=5, block_size=4, num_heads=2, head_dim=3)
    block_table = [3, 0]                    # 故意不连续，而且倒序
    k, v = torch.randn(6, 2, 3), torch.randn(6, 2, 3)

    # 分两次写：先 0~3，再 4~5（模拟 prefill 一块 + 后续）
    pool.write(1, block_table, torch.arange(0, 4), k[:4], v[:4])
    pool.write(1, block_table, torch.arange(4, 6), k[4:], v[4:])

    got_k, got_v = pool.read(1, block_table, 6)
    torch.testing.assert_close(got_k, k)
    torch.testing.assert_close(got_v, v)
    torch.testing.assert_close(pool.k[1][0, 1], k[5])   # 位置 5 → 物理块 0、偏移 1
    assert pool.k[0].abs().sum() == 0                   # 其他层不应该被写
