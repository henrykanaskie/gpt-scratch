# My GPT: Built from Scratch

> Assembled from the NeetCode ML course on [NeetCode.io](https://neetcode.io)
> Built by **Henry Kanaskie** on July 21, 2026

Every file in this project is code I wrote and submitted while completing the NeetCode ML course.
The problems progressively build from gradient descent fundamentals all the way to a working GPT.

## Project Structure

```
model/          Attention, Transformer, GPT architecture
  attention.py             Self-attention head
  multi_head_attention.py  Multi-headed attention
  transformer.py           Transformer block
  gpt.py                   GPT model
  normalization.py         Layer normalization
  batch_normalization.py   Batch normalization
  rms_normalization.py     RMS normalization
  embeddings.py            Word embeddings
  positional_encoding.py   Positional encoding
  kv_cache.py              KV-Cache for fast inference
  grouped_query_attention.py  Grouped query attention

data/           Data pipeline
  tokenizer.py                BPE tokenizer
  vocab.py                    Character-level vocabulary
  loader.py                   Batched training data loader
  dataset.py                  GPT dataset preparation
  nlp_preprocessing.py        NLP preprocessing
  tokenizer_utils.py          Tokenization edge cases

train.py        GPT training loop
generate.py     Text generation

foundations/    Neural network primitives built from scratch
  neuron.py, backprop.py, mlp.py, activations.py, loss.py,
  training_loop.py, dead_relu_detector.py, ...
```

## Quick Start

```bash
pip install -r requirements.txt
python train.py       # ~9 min on an M2 Max, writes checkpoint.pt
python generate.py    # samples text from checkpoint.pt
```

The corpus (tiny shakespeare, char-level) downloads to `data/input.txt` on first
run. Both scripts pick MPS / CUDA / CPU automatically and take flags:

```bash
python train.py --steps 6000 --model-dim 256 --blocks 6 --heads 8
python generate.py --prompt "ROMEO:" --tokens 800 --temperature 0.7 --top-k 40
```

Training saves whenever the validation loss improves and replaces `checkpoint.pt`.
To keep the old one, save somewhere else:

```bash
python train.py --steps 500 --out small.pt
python generate.py --checkpoint small.pt
```

Tested with Python 3.12, torch 2.13.0, numpy 2.5.2 and torchtyping 0.1.5.

## A note on the course files vs. running code

Everything in `model/`, `data/` and `foundations/` is what I submitted to the
grader, apart from a few bugs I fixed afterwards (batch norm, two-layer backprop,
the KV-cache mask and some edge cases). Four things in those files are grading
artifacts that make the code impossible to actually train, so `runtime.py` adapts
around them rather than editing them out:

| Artifact | Effect | Handled by |
| --- | --- | --- |
| `GPT.forward` returns `torch.round(logits, 4)` | `round` has zero derivative, so every gradient is exactly 0 and the model can never learn | `RunnableGPT.forward` drops the rounding |
| `torch.manual_seed(0)` inside every `forward` | freezes the dropout mask and resets global RNG mid-step, so consecutive batches repeat | `_rng_guard()` neutralises it during a forward pass |
| `torch.manual_seed(0)` inside every `__init__` | all attention heads start identical and compute the same thing until small gradient differences pull them apart | `RunnableGPT` re-initialises weights so the heads start different |
| causal mask built with a bare `torch.ones(...)` | always allocates on CPU, crashes on MPS/CUDA | `configure_device()` sets the torch default device |

`Solution.generate` in `generate.py` also rewinds its RNG on every token, which
makes real sampling degenerate; the `sample()` function next to it advances the
RNG normally and adds temperature / top-k.

```
runtime.py      Adapter layer + model/data wiring (RunnableGPT, batching, device)
checkpoint.pt   Best model so far, written by train.py, read by generate.py
```

## Course

This project was built by completing the [NeetCode ML Course](https://neetcode.io/practice?tab=coreSkills&topic=Machine+Learning):
- Math Foundations (gradient descent, activations, loss functions)
- Neural Networks from scratch (neuron, backprop, MLP)
- PyTorch fundamentals
- NLP pipeline (embeddings, tokenization, attention)
- Transformer architecture
- GPT model + text generation
