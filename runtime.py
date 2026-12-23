"""Runtime wiring that makes the course submissions actually runnable.

Everything under model/ and data/ is a NeetCode submission and is left as
submitted, apart from a few bug fixes. Four behaviours in those files are grader
artifacts that make the code impossible to train, so this module adapts around
them instead of editing them:

  1. GPT.forward returns torch.round(logits, decimals=4). torch.round has zero
     derivative everywhere, so loss.backward() produces all-zero gradients and
     the model can never learn. RunnableGPT.forward reimplements the same
     architecture without the rounding.

  2. GPT.forward, TransformerBlock.forward and VanillaNeuralNetwork.forward each
     call torch.manual_seed(0) on every pass. That freezes the dropout mask and
     resets global RNG mid-step, so consecutive training batches come out
     identical. _rng_guard() neutralises manual_seed for the duration of a
     forward pass.

  3. The attention mask is built with torch.ones(...) and no device argument, so
     it always lands on CPU and crashes on MPS/CUDA. configure_device() sets the
     torch default device so those bare factory calls allocate in the right place.

  4. Every __init__ calls torch.manual_seed(0) before creating its layers, so
     all attention heads in a block start with identical weights and compute the
     same thing. They only separate through the small gradient differences that
     output_proj gives them. RunnableGPT re-initialises the parameters so the
     heads start out different.
"""

import contextlib
import os
import urllib.request

import torch
import torch.nn as nn

from model.gpt import GPT
from data.vocab import Solution as VocabSolution

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "input.txt")
CORPUS_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "checkpoint.pt")


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_device(device: torch.device) -> torch.device:
    """Make bare torch factory calls (torch.ones, torch.tril) allocate on device.

    model/gpt.py builds its causal mask with torch.ones(...) and no device
    argument, which would otherwise always land on CPU and crash on MPS/CUDA.
    """
    # torch.optim lazily imports torch._dynamo, whose module-level init allocates
    # CPU probe tensors. If that import happens while the default-device mode is
    # active they get redirected and blow up, so force it to happen first.
    import torch._dynamo  # noqa: F401

    torch.set_default_device(device)
    return device


@contextlib.contextmanager
def _rng_guard():
    """Make torch.manual_seed a no-op so the course files can't reseed mid-step."""
    real = torch.manual_seed
    torch.manual_seed = lambda seed: torch.default_generator
    try:
        yield
    finally:
        torch.manual_seed = real


class RunnableGPT(GPT):
    """The submitted GPT, minus the grader artifacts that block training."""

    def __init__(self, vocab_size, context_length, model_dim, num_blocks, num_heads, seed=1337):
        super().__init__(vocab_size, context_length, model_dim, num_blocks, num_heads)
        self.context_length = context_length
        # Break the head/block weight symmetry the seeded __init__ created.
        torch.manual_seed(seed)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, context):
        with _rng_guard():
            positions = torch.arange(context.shape[1], device=context.device)
            x = self.embed(context) + self.embed_position(positions)
            x = self.transformer_blocks(x)
            x = self.final_norm(x)
            return self.vocab_projection(x)  # raw logits, no rounding


def load_corpus() -> str:
    """Read data/input.txt, downloading tiny shakespeare on first run."""
    if not os.path.exists(CORPUS_PATH):
        print(f"Downloading corpus -> {CORPUS_PATH}")
        os.makedirs(os.path.dirname(CORPUS_PATH), exist_ok=True)
        # Download under a temporary name so an interrupted run can't leave a
        # partial corpus that later runs would accept.
        partial_path = CORPUS_PATH + ".part"
        urllib.request.urlretrieve(CORPUS_URL, partial_path)
        os.replace(partial_path, CORPUS_PATH)
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return f.read()


def build_data(device: torch.device):
    """Encode the corpus with the submitted char vocab and split train/val."""
    text = load_corpus()
    vocab = VocabSolution()
    stoi, itos = vocab.build_vocab(text)
    ids = torch.tensor(vocab.encode(text, stoi), dtype=torch.long, device=device)
    split = int(0.9 * len(ids))
    return ids[:split], ids[split:], stoi, itos


def get_batch(data, context_length, batch_size):
    """Random (X, Y) batch where Y is X shifted one token right."""
    start = torch.randint(len(data) - context_length - 1, (batch_size,), device=data.device)
    X = torch.stack([data[i:i + context_length] for i in start])
    Y = torch.stack([data[i + 1:i + 1 + context_length] for i in start])
    return X, Y
