"""Summarize completed runs and evaluate on matched distractor sequences."""
import json
from pathlib import Path
from statistics import mean

import torch
from probe import gap_test, load


def compare(directory):
    """Print one row per architecture from the reports in directory.

    Read standard-length accuracies from JSON. Recompute delayed recall
    using each matching checkpoint. Each column pair is [latest, previous].
    A row is the arithmetic mean across saved runs for that architecture.
    Use a directory with matching training budgets and seed sets for a fair
    comparison. The script includes every matching report it finds.
    """
    print("Mean accuracy (%) across seeds. Each pair is latest / previous.")
    print("Model (seeds)        16 writes       64 writes      128 writes      +16 unrelated   +64 unrelated  +256 unrelated  +192 fresh")
    for name in ("transfer", "parallel", "hard", "hardparallel", "tied", "transformer"):
        # For example, tied-2.json contains the scores and tied-2.pt holds
        # the weights. Sorting makes the order deterministic. If there are
        # no reports, skip the architecture so partial runs can be inspected.
        paths = sorted(directory.glob(f"{name}-*.json"))
        if not paths:
            continue
        runs = [json.loads(p.read_text()) for p in paths]
        models = [load(p.with_suffix(".pt")) for p in paths]
        pairs = []
        # train.py writes the three lengths in the order 16, 64, 128.
        # For each length, average latest across runs, then previous across
        # runs. Keeping them separate exposes tradeoffs between the tasks.
        for idx in range(3):
            pairs.append([mean(run["results"][idx][key] for run in runs)
                          for key in ("latest", "previous")])
        for gap in (16, 64, 256):
            # Each score is a two-element list. zip(*scores) groups the
            # first item from every run together, then the second items.
            # All models face the same generated questions at a given gap.
            scores = [gap_test(model, gap) for model in models]
            pairs.append([mean(column) for column in zip(*scores)])
        # This different seed and delay were reserved for a follow-up check
        # after selecting the gate designs. Repeating the command regenerates
        # that same set. Use another unseen seed for future design checks.
        fresh = [gap_test(model, 192, seed=41853) for model in models]
        pairs.append([mean(column) for column in zip(*fresh)])
        # The reports and gap_test store fractions. Convert to percentages
        # only for display, after averaging at full available precision.
        print(f"{name:12} ({len(paths)})", " ".join(
            f"{100*a:6.2f} / {100*b:6.2f}" for a, b in pairs), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    compare(Path("runs"))
