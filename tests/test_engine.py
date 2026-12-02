"""
端到端测试：引擎的输出必须和 HF 官方 greedy generate 逐 token 一致。
不管怎么切块、怎么抢占、用哪种策略，调度只影响"什么时候算"，不影响"算出来是什么"。
"""
import pytest
import torch

from engine import LLMEngine, make_requests

MAX_NEW_TOKENS = 8
PROMPTS = [
    "Hello, my name is",
    "The history of the Roman Empire is long and complicated. "
    "It began when a small city on the Tiber river",      # 长 prompt，会被切块
    "I like",
    "Once upon a time",
]


@pytest.fixture(scope="module")
def expected(hf_greedy):
    return hf_greedy(PROMPTS, MAX_NEW_TOKENS)


def outputs(requests):
    return [r.output_ids for r in requests]


@torch.inference_mode()
def test_logits_match_hf(model, tokenizer, hf_model):
    engine = LLMEngine(model)
    req = make_requests(tokenizer, PROMPTS[1:2], 1)[0]
    ids = req.prompt_ids
    engine.block_manager.allocate(req, len(ids))

    d = model.device
    ours = model(torch.tensor(ids, device=d), torch.arange(len(ids), device=d), [len(ids)],
                 [req.block_table], engine.kv_pool)[0].cpu()
    ref = hf_model(torch.tensor([ids])).logits[0, -1]
    assert (ours - ref).abs().max() < 1e-3


@pytest.mark.parametrize("token_budget", [1, 5, 8, 10**9])
def test_any_chunk_size_matches_hf(run_engine, expected, token_budget):
    assert outputs(run_engine(PROMPTS, MAX_NEW_TOKENS, token_budget=token_budget)) == expected


@pytest.mark.parametrize("smart_policy", [False, True])
def test_small_pool_with_preemption_matches_hf(run_engine, expected, smart_policy):
    """只有 9 块，一定会发生抢占；被抢占的请求重算之后结果仍然必须正确。"""
    requests = run_engine(PROMPTS, MAX_NEW_TOKENS, num_blocks=9, smart_policy=smart_policy)
    assert outputs(requests) == expected


def test_engine_can_be_reused(model, run_engine, expected):
    """同一个引擎连续跑两批：第一批的块要全部释放，第二批才能正常用。"""
    from engine import EngineConfig
    engine = LLMEngine(model, EngineConfig(num_blocks=9))
    assert outputs(run_engine(PROMPTS, MAX_NEW_TOKENS, engine)) == expected
    assert outputs(run_engine(PROMPTS, MAX_NEW_TOKENS, engine)) == expected
