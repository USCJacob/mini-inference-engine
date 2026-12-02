"""
端到端测试共用的东西：模型只加载一次，HF greedy generate 的结果当标准答案。

    pytest                      # CPU
    TEST_DEVICE=mps  pytest     # Mac GPU
    TEST_DEVICE=cuda pytest     # NVIDIA GPU
HF 参考答案始终在 CPU 上用 fp32 算；我们的模型放在 TEST_DEVICE 上（也是 fp32），结果必须一致。
"""
import os

import pytest
import torch

from engine import EngineConfig, LLMEngine, make_requests
from model.gpt2 import GPT2

MODEL_ID = "distilbert/distilgpt2"
DEVICE = os.environ.get("TEST_DEVICE", "cpu")


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_ID)


@pytest.fixture(scope="session")
def hf_model():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()


@pytest.fixture(scope="session")
def model():
    return GPT2.from_pretrained(MODEL_ID, device=DEVICE)


@pytest.fixture(scope="session")
def hf_greedy(tokenizer, hf_model):
    """hf_greedy(prompts, max_new_tokens) → 每个 prompt 的输出 token 列表（带缓存）。"""
    cache = {}

    def run(prompts, max_new_tokens):
        out = []
        for p in prompts:
            if (p, max_new_tokens) not in cache:
                ids = tokenizer(p, return_tensors="pt").input_ids
                gen = hf_model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                        max_new_tokens=max_new_tokens,
                                        pad_token_id=tokenizer.eos_token_id)
                cache[p, max_new_tokens] = gen[0, ids.shape[1]:].tolist()
            out.append(cache[p, max_new_tokens])
        return out

    return run


@pytest.fixture(scope="session")
def run_engine(model, tokenizer):
    """run_engine(prompts, max_new_tokens, engine=None, **config) → 跑完的 requests。"""

    def run(prompts, max_new_tokens, engine=None, **config):
        engine = engine or LLMEngine(model, EngineConfig(**config))
        requests = engine.generate(make_requests(tokenizer, prompts, max_new_tokens))
        bm = engine.block_manager
        assert bm.num_free == bm.num_blocks, "块没有全部还回去"
        assert all(c == 0 for c in bm.ref_count), "引用计数没有归零"
        return requests

    return run
