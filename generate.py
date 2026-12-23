import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution:
    def generate(self, model, new_chars: int, context: TensorType[int], context_length: int, int_to_char: dict) -> str:
        generator = torch.manual_seed(0)
        initial_state = generator.get_state()
        result = []
        for i in range(new_chars):
            # crop to context length
            if context.shape[1] > context_length:
                context = context[:, -context_length:]
            logits = model(context)
            last_char = logits[:, -1, :]
            pred = nn.functional.softmax(last_char, dim=-1)
            next_token = torch.multinomial(pred, 1, generator=generator)
            generator.set_state(initial_state)
            
            context = torch.cat((context, next_token), dim=-1)
            result.append(int_to_char[next_token.item()])
        return ''.join(result)




# ---------------------------------------------------------------------------
# Runnable entry point. The Solution class above is the course submission and is
# left as-is. Note that it calls generator.set_state(initial_state) inside the
# sampling loop, which rewinds the RNG on every token so the same random draw
# repeats forever -- fine for a deterministic grader, degenerate for real text.
# The sampler below advances the RNG normally and adds temperature / top-k.
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample(model, context, new_tokens, context_length, temperature=1.0, top_k=None):
    model.eval()
    for _ in range(new_tokens):
        cropped = context[:, -context_length:]
        logits = model(cropped)[:, -1, :] / max(temperature, 1e-6)
        if top_k is not None:
            k = min(top_k, logits.shape[-1])
            threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        probs = nn.functional.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        context = torch.cat((context, next_token), dim=-1)
    return context


def main():
    import argparse
    import os
    from runtime import CHECKPOINT_PATH, RunnableGPT, configure_device, get_device

    p = argparse.ArgumentParser(description="Generate text from the trained GPT.")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40, help="0 turns top-k off")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=CHECKPOINT_PATH)
    args = p.parse_args()

    if args.tokens < 0:
        p.error("--tokens can't be negative")
    if not args.prompt:
        p.error("--prompt can't be empty")
    if not args.temperature >= 0:
        p.error("--temperature can't be negative")
    if args.top_k < 0:
        p.error("--top-k can't be negative (0 turns it off)")

    if not os.path.exists(args.checkpoint):
        raise SystemExit(
            f"No checkpoint at {args.checkpoint}.\nTrain one first: python train.py"
        )

    device = torch.device(args.device) if args.device else get_device()
    configure_device(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg, stoi, itos = ckpt["config"], ckpt["stoi"], ckpt["itos"]

    model = RunnableGPT(**cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    if args.seed is not None:
        torch.manual_seed(args.seed)
    else:
        torch.seed()  # building the model seeds the RNG, so undo that

    unknown = sorted(set(args.prompt) - set(stoi))
    if unknown:
        raise SystemExit(f"Prompt has characters outside the vocab: {unknown!r}")

    context = torch.tensor(
        [[stoi[ch] for ch in args.prompt]], dtype=torch.long, device=device
    )
    out = sample(
        model, context, args.tokens, cfg["context_length"],
        temperature=args.temperature, top_k=args.top_k or None,
    )
    print("".join(itos[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
