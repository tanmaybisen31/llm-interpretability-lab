# llm-interpretability-lab

> A local web playground for looking *inside* a small language model — logit lens, attention maps, activation steering, raw chat, and image generation, all running on your own machine.

This is a tiny, dependency-light research toy built around **Qwen3-0.6B** (28 layers, 16 attention heads/layer, ~1024-dim residual stream). A ~180-line Python HTTP server holds the model in memory and answers requests from five self-contained HTML tabs — no build step, no JS framework, no cloud. Point it at a prompt and watch the answer form layer by layer, see where each head looks, or push a hand-built concept direction into the residual stream and read the output change.

It is meant for **learning and experimentation**, not production. See [What this is (and isn't)](#what-this-is-and-isnt).

---

## Features

Five tabs, one shared model server.

### 🔬 Logit lens — per-layer predictions

![logit lens](docs/lens.png)

Reads the model's internal vector at **every** layer and asks "what token would you predict *right now*?" Drag the depth slider to climb the 28-layer stack and watch a guess sharpen from noise into the answer (here "Paris" takes the lead at layer 23), with a live top-6 candidate list and a confidence bar. Ships with four baked-in preset prompts (factual recall, arithmetic, semantic relation, common-sense reasoning) and a text box for your own prompts.

### 👁 Attention maps — 28 layers × 16 heads

![attention maps](docs/attention.png)

Renders the full attention matrix for any prompt as a lower-triangular (causal) grid: rows are query tokens, columns are the earlier tokens they attend to, brightness is weight. Step through all **28 layers** and **16 heads**, or average across heads, and the panel calls out where the last token — the one feeding the next-word prediction — is looking.

### 🎛 Activation steering — diff-of-means + live concept meter

![steering](docs/steer.png)

Define a concept from your own examples (e.g. positive vs. negative sentiment). The tool builds a **direction = avg(positive) − avg(negative)**, then generates the *same* prompt three ways — **erase** (−knob), **normal** (0), **add** (+knob) — injecting the direction into the residual stream so you can watch the generation shift (above: a hotel review swings from cold to "a beautiful, cozy place with a great view of the ocean"). You choose the injection layer(s) and strength; each injection layer builds and uses its own native direction. Two live SVG charts track a **concept meter** (how much of the direction is present at each layer) and the model's per-layer confidence.

### 💬 Chat — talk to the raw model

![chat](docs/chat.png)

A minimal chat UI over the same weights. **Chat mode** uses Qwen's assistant template; flip to **raw completion** to just continue your text. Toggle greedy vs. sampled ("creative") decoding and set the token budget. It's a 0.6B model with no guardrails — fast, and often confidently wrong, which is the point of poking at it.

### 🎨 Image — local generation with SD-Turbo

Generates 512×512 images locally with **SD-Turbo** in 1–6 steps on Apple's Metal (MPS) GPU. The pipeline is lazy-loaded on the first image request (a one-time ~2.5 GB download), then each image takes a few seconds. Guidance is disabled (turbo models ignore it).

---

## How it works

### Logit lens
Every token is a single ~1024-number vector that gets rewritten at each layer. Normally that vector is only turned into a word at the very end, by a final RMSNorm followed by the unembedding matrix (`lm_head`). The logit lens applies that **same final step early** — at every intermediate layer — so you can watch the prediction distribution evolve:

```
hidden_state[layer]  →  final_norm(·)  →  lm_head(·)  →  softmax  →  top-k tokens
```

Intermediate hidden states are raw residual-stream vectors, so the final norm is applied before unembedding. Hugging Face returns the *last* hidden state already normed, so that one skips the extra norm — which makes the top layer exactly match the model's true output.

### Steering
A concept direction is the difference of class means of the **last-token residual vector** at a chosen layer, normalized to unit length:

```
direction = avg(positive examples) − avg(negative examples)
unit      = direction / ‖direction‖
```

During generation, a forward hook adds `knob × unit` to that layer's residual-stream output (positive `knob` amplifies the concept, negative erases it). You can inject at several layers at once, each with its own native direction. The **concept meter** is a dot product — the projection of a hidden state onto a fixed reference direction (the "ruler"), read out across all layers for the erase / normal / add runs so you can see the injected signal propagate.

---

## Run it

**Requirements:** Python 3.9+, and a machine that can run PyTorch. The four language-model tabs run on **CPU** and work on any platform. The image tab is hardcoded to Apple's Metal (MPS) backend, so it currently requires an **Apple Silicon Mac**.

```bash
pip install -r requirements.txt

# start the model server (loads Qwen3-0.6B into memory)
python server.py

# then open in a browser:
#   http://localhost:8123
```

Weights are pulled from Hugging Face on first use: **Qwen3-0.6B** (~1.2 GB) at startup, and **SD-Turbo** (~2.5 GB) the first time you open the image tab. Both are cached afterward. The server binds `127.0.0.1` only (local access), on port `8123` by default (`PORT` env var to change it).

> **Note:** The presets on the logit-lens tab are pre-baked into `index.html`, so that one page renders even without the server. Everything else — custom prompts, attention, steering, chat, image — talks to `python server.py` live. To regenerate the baked presets after editing them, run `python capture.py`.

---

## Tech stack

- **PyTorch + Transformers** — Qwen3-0.6B in float32 with **eager attention** (required to read attention weights; SDPA hides them), held in memory and reused across requests. Runs on CPU.
- **Diffusers + SD-Turbo** — text-to-image, float16 on **Apple Metal (MPS)**, lazy-loaded on demand.
- **Stdlib `http.server`** — a small threaded HTTP server (~180 lines) that serves the static tabs and a handful of JSON `/api/*` endpoints, with model access serialized behind a lock.
- **Vanilla HTML/CSS/JS** — five hand-written tabs, no framework, no bundler; charts are inline SVG.

## Project layout

```
lens.py          # shared core: logit lens, attention capture, steering, chat
server.py        # live model server + JSON API (python server.py)
capture.py       # bakes preset logit-lens results into index.html
index.html       # logit lens / per-layer predictions
attention.html   # attention maps
steer.html       # activation steering + concept meter
chat.html        # raw chat
image.html       # SD-Turbo image generation
flow_data.json   # canonical copy of the baked preset data
docs/            # screenshots
```

## What this is (and isn't)

This is an **educational / research tool built on a 0.6B-parameter model**. That size is deliberate — small enough to load instantly, run on a laptop, and expose its internals cleanly — but it means the model itself is limited: it is fast, frequently and confidently wrong, and has no safety guardrails. The interpretability views (logit lens, attention, steering) are faithful readouts of *this specific small model*, not general claims about how large models behave. Treat the outputs as something to poke at and learn from, not as ground truth.

## License

MIT — see [LICENSE](LICENSE). Model weights are governed by their respective licenses on Hugging Face (Qwen3-0.6B, SD-Turbo).
