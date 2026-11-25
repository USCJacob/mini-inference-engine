"""
调度策略（choose_victim / can_admit）的测试，不用加载模型：

    pytest tests/test_policy.py -v
"""
from types import SimpleNamespace

from engine.block_manager import BlockManager
from engine.engine import can_admit, choose_victim


def req(name, num_computed=0, block_table=(), pending=0):
    return SimpleNamespace(name=name, num_computed=num_computed,
                           block_table=list(block_table), num_pending=pending)


# ---------- choose_victim ----------
def test_naive_victim_is_last():
    running = [req("A", 8, [0, 1]), req("B", 4, [2])]
    assert choose_victim(running, smart=False).name == "B"


def test_smart_victim_skips_requests_without_blocks():
    running = [req("A", 8, [0, 1]), req("D", 0, [])]   # D 一个块都没有
    assert choose_victim(running, smart=True).name == "A"


def test_smart_victim_picks_least_work_lost():
    running = [req("A", 12, [0, 1, 2]), req("B", 5, [3, 4]), req("C", 9, [5, 6, 7])]
    assert choose_victim(running, smart=True).name == "B"


def test_smart_victim_none_when_nobody_holds_blocks():
    running = [req("A"), req("B")]
    assert choose_victim(running, smart=True) is None


# ---------- can_admit ----------
def test_naive_always_admits():
    bm = BlockManager(num_blocks=1, block_size=4)
    assert can_admit(req("X", pending=100), bm, smart=False)


def test_smart_admit_checks_blocks_and_watermark():
    bm = BlockManager(num_blocks=4, block_size=4)
    # 9 个 token → 3 块，再留 1 块 watermark → 一共要 4 块
    assert can_admit(req("X", pending=9), bm, smart=True, watermark=1)
    assert not can_admit(req("X", pending=13), bm, smart=True, watermark=1)   # 4 + 1 > 4

    bm.free_blocks.pop()                                                      # 只剩 3 块
    assert not can_admit(req("X", pending=9), bm, smart=True, watermark=1)
    assert can_admit(req("X", pending=9), bm, smart=True, watermark=0)
