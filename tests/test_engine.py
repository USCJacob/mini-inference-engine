"""
端到端测试：引擎的输出必须和 HF 官方 greedy generate 逐 token 一致。
不管怎么切块、怎么抢占、用哪种策略，调度只影响"什么时候算"，不影响"算出来是什么"。
"""
import pytest
import torch

from engine import EngineConfig, LLMEngine, make_requests
from model.gpt2 import GPT2

MODEL_ID = "distilbert/distilgpt2"
MAX_NEW_TOKENS = 8
PROMPTS = [
    "Hello, my name is",
    "The history of the Roman Empire is long and complicated. "
    "It began when a small city on the Tiber river",      # 长 prompt，会被切块
    "I like",
    "Once upon a time",
]


@pytest.fixture(scope="module")
def setup():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()

    expected = []
    for p in PROMPTS:
        ids = tokenizer(p, return_tensors="pt").input_ids
        out = hf.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                          max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
        expected.append(out[0, ids.shape[1]:].tolist())

    return GPT2.from_pretrained(MODEL_ID), tokenizer, expected


def generate(setup, engine=None, **config):
    model, tokenizer, _ = setup
    engine = engine or LLMEngine(model, EngineConfig(**config))
    requests = engine.generate(make_requests(tokenizer, PROMPTS, MAX_NEW_TOKENS))
    assert engine.block_manager.num_free == engine.config.num_blocks, "块没有全部还回去"
    return [r.output_ids for r in requests]


@torch.inference_mode()
def test_logits_match_hf(setup):
    from transformers import AutoModelForCausalLM

    model, tokenizer, _ = setup
    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()
    engine = LLMEngine(model)
    ids = tokenizer(PROMPTS[1]).input_ids
    req = make_requests(tokenizer, PROMPTS[1:2], 1)[0]
    engine.block_manager.allocate(req, len(ids))

    ours = model(torch.tensor(ids), torch.arange(len(ids)), [len(ids)],
                 [req.block_table], engine.kv_pool)[0]
    ref = hf(torch.tensor([ids])).logits[0, -1]
    assert (ours - ref).abs().max() < 1e-3


@pytest.mark.parametrize("token_budget", [1, 5, 8, 10**9])
def test_any_chunk_size_matches_hf(setup, token_budget):
    assert generate(setup, token_budget=token_budget) == setup[2]


@pytest.mark.parametrize("smart_policy", [False, True])
def test_small_pool_with_preemption_matches_hf(setup, smart_policy):
    """只有 9 块，一定会发生抢占；被抢占的请求重算之后结果仍然必须正确。"""
    assert generate(setup, num_blocks=9, smart_policy=smart_policy) == setup[2]


def test_engine_can_be_reused(setup):
    """同一个引擎连续跑两批：第一批的块要全部释放，第二批才能正常用。"""
    engine = LLMEngine(setup[0], EngineConfig(num_blocks=9))
    assert generate(setup, engine) == setup[2]
    assert generate(setup, engine) == setup[2]
