import torch
import torch.nn as nn
import torch.nn.functional as F

# The GPT model is provided for you. It returns raw logits (not probabilities).
# You only need to implement the training loop below.

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        # Train the GPT model using AdamW and cross_entropy loss.
        # For each epoch: seed with torch.manual_seed(epoch),
        # sample batches from data, run forward/backward, update weights.
        # Return the final loss rounded to 4 decimals.
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        loss = 0
        for epoch in range(epochs):
            torch.manual_seed(epoch)
            start = torch.randint(high=(len(data) - context_length), size = (batch_size,))
            X = torch.stack([data[i:i + context_length] for i in start])
            Y = torch.stack([data[i+1:i+1 + context_length] for i in start])
            logits = model(X)
            b, t, v = logits.shape
            logits = torch.reshape(logits, (b * t, v))
            targets = torch.reshape(Y, (b * t,))
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return round(loss.item(), 4)


# ---------------------------------------------------------------------------
# Runnable entry point. The Solution class above is the course submission and is
# left as-is; this is the wiring that makes `python train.py` actually train.
# ---------------------------------------------------------------------------

def _estimate_loss(model, train_data, val_data, context_length, batch_size, iters=20):
    from runtime import get_batch
    model.eval()
    out = {}
    with torch.no_grad():
        for name, data in (("train", train_data), ("val", val_data)):
            losses = torch.zeros(iters)
            for k in range(iters):
                X, Y = get_batch(data, context_length, batch_size)
                logits = model(X)
                losses[k] = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)
                ).item()
            out[name] = losses.mean().item()
    model.train()
    return out


def main():
    import argparse
    import os
    import shlex
    import time
    from runtime import (
        CHECKPOINT_PATH, RunnableGPT, build_data, configure_device, get_batch, get_device,
    )

    p = argparse.ArgumentParser(description="Train the from-scratch GPT on tiny shakespeare.")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--context-length", type=int, default=128)
    p.add_argument("--model-dim", type=int, default=192)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=str, default=CHECKPOINT_PATH,
                   help="where to save the checkpoint")
    args = p.parse_args()

    for name in ("steps", "batch_size", "context_length", "model_dim", "blocks", "heads",
                 "eval_every"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.model_dim % args.heads != 0:
        p.error("--model-dim must be divisible by --heads")
    if not os.path.isdir(os.path.dirname(os.path.abspath(args.out))):
        p.error(f"--out folder does not exist: {args.out}")
    if os.path.isdir(args.out):
        p.error(f"--out must be a file, not a folder: {args.out}")

    device = torch.device(args.device) if args.device else get_device()
    configure_device(device)
    train_data, val_data, stoi, itos = build_data(device)
    vocab_size = len(stoi)

    print(f"device={device}  vocab_size={vocab_size}  "
          f"train_tokens={len(train_data):,}  val_tokens={len(val_data):,}", flush=True)

    model = RunnableGPT(
        vocab_size, args.context_length, args.model_dim, args.blocks, args.heads
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params:,}  steps={args.steps}  batch={args.batch_size}  "
          f"ctx={args.context_length}  dim={args.model_dim}  "
          f"blocks={args.blocks}  heads={args.heads}\n", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start = time.time()

    if os.path.exists(args.out):
        print(f"Replacing {args.out} at the first evaluation (use --out to keep it)\n",
              flush=True)

    def save_checkpoint():
        # Write to a temporary name first so an interrupted save can't corrupt the file.
        partial_path = args.out + ".part"
        torch.save({
            "model_state": model.state_dict(),
            "stoi": stoi,
            "itos": itos,
            "config": {
                "vocab_size": vocab_size,
                "context_length": args.context_length,
                "model_dim": args.model_dim,
                "num_blocks": args.blocks,
                "num_heads": args.heads,
            },
        }, partial_path)
        os.replace(partial_path, args.out)

    best_val = float("inf")

    for step in range(1, args.steps + 1):
        X, Y = get_batch(train_data, args.context_length, args.batch_size)
        logits = model(X)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), Y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps:
            stats = _estimate_loss(
                model, train_data, val_data, args.context_length, args.batch_size
            )
            elapsed = time.time() - start
            print(f"step {step:>5}/{args.steps}  "
                  f"train {stats['train']:.4f}  val {stats['val']:.4f}  "
                  f"({elapsed:.0f}s)", flush=True)
            if stats["val"] < best_val:
                best_val = stats["val"]
                save_checkpoint()

    if best_val == float("inf"):
        raise SystemExit("\nThe loss was never finite, so no checkpoint was saved.")
    print(f"\nSaved best checkpoint (val {best_val:.4f}) -> {args.out}")
    if args.out == CHECKPOINT_PATH:
        print("Now run: python generate.py")
    else:
        print(f"Now run: python generate.py --checkpoint {shlex.quote(args.out)}")


if __name__ == "__main__":
    main()
