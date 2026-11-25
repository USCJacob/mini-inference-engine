# run_distilgpt2.py
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.generation import generate


def main():
    model_id = "distilbert/distilgpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).eval()

    # 把模型输出转成你的 generate() 需要的 (logits, cache)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    def forward(input_ids, past_key_values=None, attention_mask=None):
        # 每行独立给真实 token 编号，从 0 开始
        position_ids = attention_mask.long().cumsum(dim=1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)

        # Prefill 取整个 prompt 的位置；decode 只取本轮输入的位置
        new_len = input_ids.shape[1]
        position_ids = position_ids[:, -new_len:]

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return output.logits, output.past_key_values

    prompts = ["Hello world", "The dog ran to the"]
    batch = tokenizer(prompts, padding=True, return_tensors="pt")

    output_ids = generate(
        forward,
        batch.input_ids,
        attention_mask=batch.attention_mask,
        max_new_tokens=10,
        temperature=0.0,
    )

    for ids in output_ids:
        print(tokenizer.decode(ids, skip_special_tokens=True).rstrip())



if __name__ == "__main__":
    main()