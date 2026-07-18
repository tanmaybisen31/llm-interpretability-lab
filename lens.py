"""
lens.py — shared logit-lens core, used by both capture.py (batch) and server.py (live).

THE IDEA: a token is a single ~1024-number vector that gets rewritten at every
layer. Normally it's turned into a word only at the end; the logit lens applies
that final step EARLY, at every layer, so we can watch the answer form.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOP_K = 6  # candidate words kept per layer

# We focus on a single model now.
MODELS = [
    {"key": "qwen", "name": "Qwen3-0.6B",  "hf_id": "Qwen/Qwen3-0.6B"},
]


def _final_norm_and_head(model):
    """Locate the model's final norm + unembedding (named differently per arch)."""
    if hasattr(model, "model") and hasattr(model.model, "norm"):      # Qwen / Llama style
        return model.model.norm, model.lm_head
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):  # GPT-2 style
        return model.transformer.ln_f, model.lm_head
    raise RuntimeError("Could not locate final norm / lm_head for this model.")


def load_models():
    """Load every model ONCE. Returns {key: bundle}. Reuse across many prompts."""
    bundles = {}
    for spec in MODELS:
        print(f"  loading {spec['name']} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(spec["hf_id"])
        # eager attention is required to read out attention weights (sdpa hides them).
        model = AutoModelForCausalLM.from_pretrained(
            spec["hf_id"], dtype=torch.float32, attn_implementation="eager").eval()
        final_norm, lm_head = _final_norm_and_head(model)
        bundles[spec["key"]] = {
            "name": spec["name"], "tok": tok, "model": model,
            "final_norm": final_norm, "lm_head": lm_head,
        }
    return bundles


def logit_lens(bundle, prompt, top_k=TOP_K):
    """Run one prompt through one model, applying the logit lens at every layer.
    Returns {"num_layers": N, "layers": [{"layer": i, "top": [{token, prob}, ...]}, ...]}."""
    tok, model = bundle["tok"], bundle["model"]
    final_norm, lm_head = bundle["final_norm"], bundle["lm_head"]

    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)

    hidden_states = out.hidden_states           # tuple: (embeddings, layer_1, ..., layer_N)
    num_layers = len(hidden_states) - 1

    layers = []
    for layer_idx, hs in enumerate(hidden_states):
        vec = hs[0, -1, :]                       # last position = prediction for the NEXT token

        # Intermediate states are raw residual-stream (pre final-norm) -> apply the norm.
        # HuggingFace returns the LAST state already normed -> skip it to avoid double-norm
        # (which also makes the final layer exactly match the model's true output).
        with torch.no_grad():
            normed = vec if layer_idx == num_layers else final_norm(vec)
            logits = lm_head(normed)
            probs = torch.softmax(logits, dim=-1)
            top_p, top_i = torch.topk(probs, top_k)

        top = [{"token": tok.decode([int(i)]), "prob": round(float(p), 4)}
               for p, i in zip(top_p, top_i)]
        layers.append({"layer": layer_idx, "top": top})

    return {"num_layers": num_layers, "layers": layers}


def chat(bundle, messages, max_new_tokens=200, temperature=0.0, mode="chat"):
    """Generate a reply. mode='chat' uses Qwen's chat template (assistant behavior);
    mode='raw' just continues the text of the last message (plain completion)."""
    model, tok = bundle["model"], bundle["tok"]
    if mode == "raw":
        text = messages[-1]["content"] if messages else ""
    else:
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt")
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        g = model.generate(**ids, **kw)
    return tok.decode(g[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()


def build_direction(bundle, pos, neg, layer):
    """direction = average(positive examples) - average(negative examples),
    measured as the last-token residual vector at `layer`. Returned unit-length."""
    model, tok = bundle["model"], bundle["tok"]

    def last_vec(text):
        out = model(**tok(text, return_tensors="pt"), output_hidden_states=True)
        return out.hidden_states[layer + 1][0, -1, :].detach()   # +1: index 0 = embedding

    with torch.no_grad():
        pm = torch.stack([last_vec(t) for t in pos]).mean(0)
        nm = torch.stack([last_vec(t) for t in neg]).mean(0)
    d = pm - nm
    return d / d.norm()


def _format(bundle, prompt, mode):
    """raw = use the text as-is (completion); chat = wrap in Qwen's assistant template
    (no system prompt — just a user turn)."""
    if mode == "chat":
        return bundle["tok"].apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    return prompt


def _inject_hooks(model, pairs):
    """pairs: list of (layer_index, vector). Adds each vector to its own layer's
    residual stream (native per-layer steering). Returns handles to remove later."""
    handles = []
    for L, vec in pairs:
        def make(v):
            def hook(m, i, o):
                return (o[0] + v,) + tuple(o[1:]) if isinstance(o, tuple) else o + v
            return hook
        handles.append(model.model.layers[L].register_forward_hook(make(vec)))
    return handles


def steer_generate(bundle, prompt, injections, knob, meter_unit, max_new_tokens=80, mode="raw"):
    """injections: list of (layer, unit_direction). Each layer gets knob*its-own-unit
    injected (native steering). meter = projection of the final vector onto meter_unit."""
    model, tok = bundle["model"], bundle["tok"]
    pairs = [(L, knob * u) for L, u in injections] if knob else []
    handles = _inject_hooks(model, pairs)
    ids = tok(_format(bundle, prompt, mode), return_tensors="pt")
    try:
        with torch.no_grad():
            g = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            text = tok.decode(g[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
            meter = float(model(**ids, output_hidden_states=True).hidden_states[-1][0, -1, :] @ meter_unit)
    finally:
        for h in handles:
            h.remove()
    return text.strip().replace("\n", " "), meter


def _readout(bundle, vec, is_last):
    """logit-lens at one vector → (top probability, entropy). Measures 'how sure'."""
    fn, lm = bundle["final_norm"], bundle["lm_head"]
    with torch.no_grad():
        logits = lm(vec if is_last else fn(vec))
        p = torch.softmax(logits, dim=-1)
        top = float(p.max())
        ent = float(-(p * (p + 1e-12).log()).sum())
    return top, ent


def trace(bundle, prompt, injections, knob, meter_unit, mode="raw"):
    """Per-layer measurements for the prompt's last token. Meter projects onto
    meter_unit (a fixed ruler); steered runs inject each layer's native direction.
       - normal / steered_pos (+knob) / steered_neg (-knob)
       - confidence / entropy (logit lens)."""
    model, tok = bundle["model"], bundle["tok"]
    ids = tok(_format(bundle, prompt, mode), return_tensors="pt")
    N = model.config.num_hidden_layers

    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)
    normal_meter, conf, ent = [], [], []
    for L in range(N + 1):
        v = out.hidden_states[L][0, -1, :]
        normal_meter.append(round(float(v @ meter_unit), 3))
        c, e = _readout(bundle, v, L == N)
        conf.append(round(c, 4)); ent.append(round(e, 3))

    def steered(kn):
        handles = _inject_hooks(model, [(L, kn * u) for L, u in injections])
        try:
            with torch.no_grad():
                o2 = model(**ids, output_hidden_states=True)
        finally:
            for h in handles:
                h.remove()
        return [round(float(o2.hidden_states[L][0, -1, :] @ meter_unit), 3) for L in range(N + 1)]

    return {"num_layers": N, "inject_layers": [L for L, _ in injections], "knob": knob,
            "normal_meter": normal_meter,
            "steered_pos": steered(knob), "steered_neg": steered(-knob),
            "confidence": conf, "entropy": ent}


def attention(bundle, prompt):
    """Capture every attention map for one prompt.
    Returns tokens + a [layer][head][query][key] array of attention weights.
    Each [query] row is a probability distribution over the keys it attends to
    (causal: a token can only attend to itself and earlier tokens)."""
    tok, model = bundle["tok"], bundle["model"]
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, output_attentions=True)

    atts = out.attentions                 # tuple[num_layers] of [1, heads, seq, seq]
    tokens = [tok.decode([int(t)]) for t in inputs.input_ids[0]]
    # round to 4 dp to keep the JSON small
    attn = [[[[round(float(w), 4) for w in qrow] for qrow in head]
             for head in layer[0]] for layer in atts]
    return {
        "tokens": tokens,
        "num_layers": len(atts),
        "num_heads": int(atts[0].shape[1]),
        "attn": attn,
    }
