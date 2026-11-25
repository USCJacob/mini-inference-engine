import torch


@torch.inference_mode()
def step(model, step_input, cache=None, temperature=0.0, attention_mask=None):
    kwargs = {"past_key_values": cache}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask

    logits, cache = model(step_input, **kwargs)
    last_logits = logits[:, -1, :]

    if temperature == 0:
        next_token = last_logits.argmax(dim=-1, keepdim=True)
    elif temperature > 0:
        probs = torch.softmax(last_logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
    else:
        raise ValueError("temperature 必须大于等于 0")

    return next_token, cache


@torch.inference_mode()
def generate(model, input_ids, max_new_tokens=10, temperature=0.0,
             attention_mask=None):
    generated_ids = input_ids
    step_input = input_ids
    cache = None

    for _ in range(max_new_tokens):
        next_token, cache = step(
            model, step_input, cache, temperature,
            attention_mask=attention_mask,
        )

        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        step_input = next_token

        if attention_mask is not None:
            new_column = torch.ones_like(attention_mask[:, :1])
            attention_mask = torch.cat([attention_mask, new_column], dim=1)

    return generated_ids