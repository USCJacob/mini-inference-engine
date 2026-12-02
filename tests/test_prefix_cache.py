"""
Prefix caching 的测试。前半部分不用加载模型，按 TODO 顺序排列：

    pytest tests/test_prefix_cache.py -v -k "refcount"   # TODO 1、2
    pytest tests/test_prefix_cache.py -v -k "hash"       # TODO 3、4
    pytest tests/test_prefix_cache.py -v -k "match_"     # TODO 5
    pytest tests/test_prefix_cache.py -v                 # 全部（TODO 6 之后端到端也要过）
"""
import pytest

from engine.block_manager import BlockManager, block_hashes
from engine.request import Request


def make_req(tokens, num_computed=0):
    return Request("X", list(tokens), max_new_tokens=1, num_computed=num_computed)


def computed(bm, tokens):
    """模拟一个请求把 tokens 全部算完：申请块、num_computed 推进、登记满块。"""
    req = make_req(tokens)
    bm.allocate(req, len(tokens))
    req.num_computed = len(tokens)
    bm.cache_full_blocks(req)
    return req


# ---------- TODO 1、2：引用计数 ----------
def test_refcount_allocate_sets_one():
    bm = BlockManager(num_blocks=4, block_size=4)
    req = make_req(range(5))
    bm.allocate(req, 5)
    assert [bm.ref_count[b] for b in req.block_table] == [1, 1]
    assert bm.num_free == 2


def test_refcount_shared_block_freed_only_when_last_user_leaves():
    bm = BlockManager(num_blocks=4, block_size=4)
    a, b = make_req(range(4)), make_req(range(4))
    bm.allocate(a, 4)
    b.block_table = list(a.block_table)          # 手动让 b 共用 a 的块
    bm.ref_count[a.block_table[0]] += 1
    shared = a.block_table[0]

    bm.free(a)
    assert bm.ref_count[shared] == 1 and shared not in bm.free_blocks   # b 还在用
    bm.free(b)
    assert bm.ref_count[shared] == 0 and shared in bm.free_blocks


def test_refcount_lru_order_and_tail_first():
    bm = BlockManager(num_blocks=4, block_size=4)
    req = make_req(range(12))
    bm.allocate(req, 12)
    head, mid, tail = req.block_table
    bm.free(req)
    # 剩下那个从没用过的块最久没用，排最前；然后是尾、中、头
    assert bm.free_blocks[1:] == [tail, mid, head]


# ---------- TODO 3：哈希 ----------
def test_hash_only_full_blocks():
    assert len(block_hashes([1, 2, 3, 4, 5], 2)) == 2
    assert block_hashes([1], 2) == []


def test_hash_depends_on_everything_before():
    a = block_hashes([1, 2, 7, 8], 2)
    b = block_hashes([3, 4, 7, 8], 2)
    assert a[1] != b[1]                           # 第 2 块内容一样，但前文不同


def test_hash_is_prefix_stable():
    long = block_hashes([1, 2, 3, 4, 5, 6], 2)
    assert block_hashes([1, 2, 3, 4], 2) == long[:2]
    assert block_hashes([1, 2, 3, 4, 9, 9], 2)[:2] == long[:2]


# ---------- TODO 4：登记满块 ----------
def test_hash_registered_after_compute():
    bm = BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=True)
    req = computed(bm, range(10))                 # 2 个满块 + 1 个不满
    assert len(bm.hash_to_block) == 2
    assert set(bm.hash_to_block.values()) == set(req.block_table[:2])
    assert req.block_table[2] not in bm.block_hash


def test_hash_evicted_when_block_reused():
    bm = BlockManager(num_blocks=2, block_size=4, enable_prefix_cache=True)
    bm.free(computed(bm, range(8)))               # 2 块都进了缓存，ref_count=0
    assert len(bm.hash_to_block) == 2
    bm.allocate(make_req(range(100, 104)), 4)     # 新内容必须占掉一块
    assert len(bm.hash_to_block) == 1             # 那块要从缓存里除名


# ---------- TODO 5：命中 ----------
def test_match_reuses_cached_blocks():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=True)
    a = computed(bm, range(10))
    b = make_req(list(range(8)) + [99, 98, 97])   # 前 8 个和 a 一样
    assert bm.match_prefix(b) == 8
    assert b.block_table == a.block_table[:2] and b.num_computed == 8
    assert [bm.ref_count[x] for x in b.block_table] == [2, 2]


def test_match_stops_at_first_miss():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=True)
    computed(bm, range(12))
    b = make_req([0, 1, 2, 3, 0, 0, 0, 0, 8, 9, 10, 11, 5])
    assert bm.match_prefix(b) == 4                # 第 3 块内容一样，但第 2 块已经断了


def test_match_after_free_takes_block_back():
    bm = BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=True)
    bm.free(computed(bm, range(8)))
    assert bm.num_free == 4
    b = make_req(range(9))
    assert bm.match_prefix(b) == 8
    assert bm.num_free == 2                       # 两块被捞回来了


def test_match_leaves_at_least_one_token():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=True)
    computed(bm, range(8))
    b = make_req(range(8))                        # 和缓存完全一样
    assert bm.match_prefix(b) == 4                # 只命中 1 块，留最后一块重新算，才有 logits
    assert b.num_pending == 4


def test_match_disabled():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=False)
    computed(bm, range(8))
    assert bm.match_prefix(make_req(range(9))) == 0


# ---------- TODO 6：端到端 ----------
SYSTEM = "You are a helpful assistant. Answer the question below in one short sentence.\nQuestion:"
SHARED_PROMPTS = [SYSTEM + q for q in [
    " What is the capital of France?",
    " Why is the sky blue?",
    " How do plants make food?",
    " What is two plus two?",
]]
MAX_NEW_TOKENS = 8


@pytest.mark.parametrize("max_running", [1, 2])
def test_shared_prefix_matches_hf_and_saves_compute(run_engine, hf_greedy, max_running):
    expected = hf_greedy(SHARED_PROMPTS, MAX_NEW_TOKENS)
    off = run_engine(SHARED_PROMPTS, MAX_NEW_TOKENS, max_running=max_running)
    on = run_engine(SHARED_PROMPTS, MAX_NEW_TOKENS, max_running=max_running,
                    enable_prefix_cache=True)

    assert [r.output_ids for r in on] == expected
    assert sum(r.num_cached for r in on) > 0
    assert sum(r.num_scheduled for r in on) < sum(r.num_scheduled for r in off)
    if max_running == 1:                          # 一个一个来：后面每个都能命中 system prompt 的 4 块
        assert all(r.num_cached >= 16 for r in on[1:])


def test_same_round_requests_cannot_share(run_engine):
    """
    4 个请求在同一轮被接纳：那时候谁都还没算，缓存是空的，所以谁也命中不了。
    缓存只对"后到的"请求有用（真实服务里请求是陆续到达的，所以照样很有用）。
    """
    on = run_engine(SHARED_PROMPTS, MAX_NEW_TOKENS, max_running=4, enable_prefix_cache=True)
    assert sum(r.num_cached for r in on) == 0


@pytest.mark.parametrize("smart_policy", [False, True])
def test_prefix_cache_with_preemption_matches_hf(run_engine, hf_greedy, smart_policy):
    expected = hf_greedy(SHARED_PROMPTS, MAX_NEW_TOKENS)
    requests = run_engine(SHARED_PROMPTS, MAX_NEW_TOKENS, num_blocks=12,
                          smart_policy=smart_policy, enable_prefix_cache=True)
    assert [r.output_ids for r in requests] == expected
    assert sum(r.num_preempted for r in requests) > 0, "块给少点，确保真的触发了抢占"


def test_cache_survives_across_generate_calls(model, run_engine, hf_greedy):
    from engine import EngineConfig, LLMEngine
    engine = LLMEngine(model, EngineConfig(enable_prefix_cache=True))
    expected = hf_greedy(SHARED_PROMPTS, MAX_NEW_TOKENS)
    run_engine(SHARED_PROMPTS, MAX_NEW_TOKENS, engine)
    second = run_engine(SHARED_PROMPTS, MAX_NEW_TOKENS, engine)
    assert [r.output_ids for r in second] == expected
    assert all(r.num_cached >= 20 for r in second)   # 第二批：整个 prompt 几乎全命中
