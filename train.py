"""Reproduce the comparison on CPU with identical data for each model."""
import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from recall import EVENTS, batch, build


@torch.inference_mode()
def evaluate(model, length, seed, batches=32):
    """Measure recall at a fixed number of writes on newly generated data.

    By default, 32 batches of 128 give 4,096 questions total. The two
    question kinds can occur different numbers of times. Return separate
    accuracies as fractions, plus raw counts so the denominators are clear.
    Index 0 always means latest and index 1 means previous.
    """
    # eval() puts modules such as dropout into evaluation mode. The decorator
    # above separately disables gradient tracking during scoring. The caller
    # evaluates only after training, so leaving the model in eval mode is safe.
    model.eval()
    # A local generator makes the evaluation examples independent of how
    # many random numbers were consumed during initialization or training.
    rng = torch.Generator().manual_seed(seed)
    hits = torch.zeros(2, dtype=torch.long)
    counts = torch.zeros_like(hits)
    for _ in range(batches):
        x, y = batch(128, length, rng)
        # Remove the query ID offset. The low bit picks the question kind.
        # argmax takes the index of the largest of eight scores per row.
        # Applying softmax first would preserve the same ordering.
        kind = (x[:, -1] - EVENTS) % 2
        right = model(x).argmax(-1) == y
        # Boolean indexing keeps only correct answers for the numerator.
        # For kinds [0,1,1] and right [True,False,True] we add [1,1] hits
        # and [1,2] attempts. minlength keeps both bins even with no hits.
        hits += torch.bincount(kind[right], minlength=2)
        counts += torch.bincount(kind, minlength=2)
    # Convert tensors to plain Python numbers and lists for the JSON report.
    # Accumulating counts first weights every question equally within its kind.
    return dict(length=length, latest=hits[0].item()/counts[0].item(),
                previous=hits[1].item()/counts[1].item(),
                correct=hits.tolist(), counts=counts.tolist())


def train(name, seed, steps, directory):
    """Fit one model from random weights and save its predictions' accuracy.

    name selects the architecture in recall.build(). seed identifies the
    repeat. Each step is one optimizer update on 128 newly sampled histories.
    At 1,500 steps that is 192,000 training examples. directory receives a
    model checkpoint and a separate human-readable report for this repeat.
    """
    # Keep three random streams separate. PyTorch's global generator sets
    # the initial weights. Python selects a length for each batch. The local
    # PyTorch generator produces the writes and queries. Different networks
    # consume different numbers of random weights, but the same seed still
    # gives them identical training examples in identical order.
    torch.manual_seed(seed)
    lengths = random.Random(seed)
    rng = torch.Generator().manual_seed(10000 + seed)
    model = build(name)
    # numel counts scalar entries in each weight matrix and bias vector.
    # Fixed buffers and the temporary recurrent state are excluded.
    params = sum(p.numel() for p in model.parameters())
    print(f"{name} seed={seed} parameters={params:,}", flush=True)
    # AdamW tracks moving averages of gradients and their squares to scale
    # each parameter's update. It applies weight decay separately. The cosine
    # schedule starts at 0.004 and moves toward 0.0004 over the whole run,
    # taking smaller steps near the end. Changing steps changes this curve.
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0004)
    # Only time the training loop. Evaluation and saving happen afterward.
    start = time.perf_counter()
    for step in range(1, steps + 1):
        # Python randint includes both endpoints. All examples in a batch
        # have the same number of writes, so we never need padding tokens.
        # x has shape [128, length+1] and y is a vector of 128 digit IDs.
        x, y = batch(128, lengths.randint(8, 24), rng)
        # PyTorch accumulates gradients across backward calls. Clear the
        # previous batch's gradients before computing the next update.
        opt.zero_grad(set_to_none=True)
        # Forward pass. model(x) gives [128,8] raw scores. Cross-entropy
        # computes the mean negative log probability of the correct digit
        # using a numerically stable log-softmax internally. Equal scores
        # give a loss of log(8), about 2.079. Confident correct predictions
        # approach zero loss. The loss is distinct from accuracy.
        loss = F.cross_entropy(model(x), y)
        # Backpropagation computes how each parameter affected the loss.
        # In RegisterNet the gradient travels backward through the sequence
        # of memory updates, so the final label can teach earlier gates.
        loss.backward()
        # If the combined gradient norm exceeds 1, shrink all gradients by
        # the same factor. A nonfinite norm aborts before corrupting weights.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        # Only opt.step changes the learned weights. Advance the schedule
        # afterward to prepare the learning rate for the next update.
        opt.step()
        scheduler.step()
        if step % 250 == 0 or step == steps:
            # This is the loss of the current batch before its update.
            print(f"  step {step} loss {loss.item():.4f}", flush=True)
    elapsed = time.perf_counter() - start

    # Length 16 is inside the training range. Lengths 64 and 128 ask how
    # the model handles longer streams. The queried key may have appeared
    # recently in any of them. probe.gap_test measures forgetting separately.
    # Using length alone to choose a seed matches test data across all runs.
    results = [evaluate(model, length, 900000 + length) for length in (16, 64, 128)]
    for r in results:
        print(f"  {r['length']:3} writes  latest {r['latest']:.2%}  previous {r['previous']:.2%}")
    print(f"  trained in {elapsed:.1f}s", flush=True)
    directory.mkdir(exist_ok=True, parents=True)
    stem = directory / f"{name}-{seed}"
    # state_dict includes learned parameters and persistent buffers, such
    # as the Transformer's attention slopes. The name lets probe.load pick
    # the matching architecture. The file omits optimizer, scheduler and RNG
    # state, so it supports prediction but cannot exactly resume this run.
    torch.save(dict(name=name, weights=model.state_dict()), stem.with_suffix(".pt"))
    # compare.py pairs the JSON report with its .pt file by filename stem.
    # Reusing a directory with the same model and seed replaces both files.
    report = dict(name=name, seed=seed, steps=steps, parameters=params,
                  seconds=elapsed, results=results)
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    # This guard keeps importing evaluate or train from starting a run.
    # --models and --seeds each take a space-separated list. The defaults
    # run all six architectures for seed 1. --threads limits CPU threads
    # used within tensor operations. The two loops run models sequentially.
    parser = argparse.ArgumentParser(description=__doc__)
    models = ["transfer", "parallel", "hard", "hardparallel", "tied", "transformer"]
    parser.add_argument("--models", nargs="+", default=models, choices=models)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(args.threads)
    for seed in args.seeds:
        for name in args.models:
            train(name, seed, args.steps, args.out)
