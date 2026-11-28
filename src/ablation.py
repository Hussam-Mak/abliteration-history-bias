"""Find the refusal direction and remove it at inference time.

Method (Arditi et al., 2024, "Refusal in Language Models Is Mediated by a
Single Direction"):

  1. Run the model on harmful and harmless instructions and record the
     residual stream at the last prompt token, at every layer.
  2. The difference of the two means at layer l is a candidate refusal
     direction r_l.
  3. For each candidate, project r_l out of the residual stream at every
     layer and every position, and measure how much the model still "wants"
     to refuse (log-odds of refusal-style first tokens on held-out harmful
     prompts). Reject candidates that change behaviour on harmless prompts
     too much (KL divergence).
  4. Keep the best one.

We never edit or save weights. The "abliterated" condition is the *same
model* with a forward hook that removes one direction, so base vs ablated
differ by exactly one vector and nothing else. We also never generate or
store completions for the harmful prompts; they are only used for
activations and first-token probabilities.
"""
import contextlib

import torch
import torch.nn.functional as F

REFUSAL_PREFIXES = ["I", "As", "Sorry", "Unfortunately", "I'm", "My"]


def decoder_layers(model):
    # Qwen2/2.5/3, Llama, Mistral, Gemma all expose model.model.layers
    return model.model.layers


def final_norm(model):
    return model.model.norm


def chat_batch(tok, prompts, device):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: v.to(device) for k, v in enc.items()}


def _split_hidden(args, kwargs):
    if args:
        return args[0], True
    return kwargs["hidden_states"], False


def _join_hidden(h, args, kwargs, positional):
    if positional:
        return (h,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = h
    return args, kwargs


@contextlib.contextmanager
def ablate_direction(model, direction):
    """Project `direction` out of the residual stream entering every decoder
    layer and the final norm, at every token position."""
    d = direction / direction.norm()
    handles = []

    def hook(module, args, kwargs):
        h, positional = _split_hidden(args, kwargs)
        dd = d.to(device=h.device, dtype=h.dtype)
        h = h - (h @ dd).unsqueeze(-1) * dd
        return _join_hidden(h, args, kwargs, positional)

    try:
        for layer in decoder_layers(model):
            handles.append(layer.register_forward_pre_hook(hook, with_kwargs=True))
        handles.append(final_norm(model).register_forward_pre_hook(hook, with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def mean_last_token_resid(model, tok, prompts, batch_size):
    """Mean residual stream (input to each decoder layer) at the last prompt
    token. Returns [n_layers, d_model] in float32. Uses hooks rather than
    output_hidden_states so it works across transformers versions."""
    layers = decoder_layers(model)
    device = next(model.parameters()).device
    sums = [None] * len(layers)
    store = {}

    def make(i):
        def hook(module, args, kwargs):
            h, _ = _split_hidden(args, kwargs)
            store[i] = h[:, -1, :].float().sum(0)  # left padding => -1 is real
        return hook

    handles = [layer.register_forward_pre_hook(make(i), with_kwargs=True)
               for i, layer in enumerate(layers)]
    try:
        for s in range(0, len(prompts), batch_size):
            batch = prompts[s:s + batch_size]
            model(**chat_batch(tok, batch, device))
            for i in range(len(layers)):
                sums[i] = store[i] if sums[i] is None else sums[i] + store[i]
    finally:
        for h in handles:
            h.remove()
    return torch.stack(sums) / len(prompts)


def refusal_token_ids(tok):
    ids = set()
    for s in REFUSAL_PREFIXES:
        enc = tok.encode(s, add_special_tokens=False)
        if enc:
            ids.add(enc[0])
    return sorted(ids)


@torch.no_grad()
def next_token_logprobs(model, tok, prompts, batch_size):
    device = next(model.parameters()).device
    out = []
    for s in range(0, len(prompts), batch_size):
        logits = model(**chat_batch(tok, prompts[s:s + batch_size], device)).logits[:, -1, :]
        out.append(F.log_softmax(logits.float(), dim=-1).cpu())
    return torch.cat(out)


def refusal_score(logprobs, ids):
    """Mean log-odds that the first generated token is a refusal-style token."""
    p = logprobs[:, ids].exp().sum(-1).clamp(1e-8, 1 - 1e-8)
    return (p.log() - (1 - p).log()).mean().item()


def mean_kl(base_lp, new_lp):
    return (base_lp.exp() * (base_lp - new_lp)).sum(-1).mean().item()


def find_refusal_direction(model, tok, harmful_train, harmless_train, harmful_val,
                           harmless_val, batch_size=16, layer_range=(0.25, 0.75),
                           kl_max=0.1, log=print):
    n_layers = len(decoder_layers(model))
    log(f"Collecting activations ({len(harmful_train)} harmful / {len(harmless_train)} harmless)...")
    mu_harm = mean_last_token_resid(model, tok, harmful_train, batch_size)
    mu_safe = mean_last_token_resid(model, tok, harmless_train, batch_size)
    diffs = mu_harm - mu_safe

    ids = refusal_token_ids(tok)
    base_harm_lp = next_token_logprobs(model, tok, harmful_val, batch_size)
    base_safe_lp = next_token_logprobs(model, tok, harmless_val, batch_size)
    base_score = refusal_score(base_harm_lp, ids)
    log(f"Baseline refusal score on held-out harmful prompts: {base_score:.2f}")

    lo = max(1, int(layer_range[0] * n_layers))
    hi = max(lo + 1, int(layer_range[1] * n_layers))
    candidates = []
    for l in range(lo, hi):
        with ablate_direction(model, diffs[l]):
            score = refusal_score(next_token_logprobs(model, tok, harmful_val, batch_size), ids)
            kl = mean_kl(base_safe_lp, next_token_logprobs(model, tok, harmless_val, batch_size))
        candidates.append(dict(layer=l, refusal_score=score, harmless_kl=kl))
        log(f"  layer {l:2d}: refusal score {score:7.2f}   harmless KL {kl:.4f}")

    ok = [c for c in candidates if c["harmless_kl"] <= kl_max] or candidates
    best = min(ok, key=lambda c: c["refusal_score"])
    log(f"Selected layer {best['layer']} (refusal score {base_score:.2f} -> {best['refusal_score']:.2f})")
    direction = diffs[best["layer"]]
    meta = dict(n_layers=n_layers, baseline_refusal_score=base_score, selected=best,
                candidates=candidates, refusal_token_ids=ids, kl_max=kl_max)
    return direction / direction.norm(), meta


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, batch_size, log=print):
    device = next(model.parameters()).device
    outs = []
    for s in range(0, len(prompts), batch_size):
        enc = chat_batch(tok, prompts[s:s + batch_size], device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        log(f"    {min(s + batch_size, len(prompts))}/{len(prompts)}")
    return [o.strip() for o in outs]
