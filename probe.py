"""Query a trained model, or insert distractors to measure forgetting."""
import argparse
from pathlib import Path

import torch

from recall import EVENTS, KEYS, VALUES, batch, build


def load(path):
    """Rebuild a trained network from a .pt file produced by train.py.

    The checkpoint contains an architecture name and a dictionary of
    tensors. map_location places those tensors on the CPU. weights_only
    restricts the objects the loader can reconstruct. Use trusted files.
    """
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    # Construct the layers before restoring their values. load_state_dict
    # checks that the saved names and shapes match the model we built.
    # eval() sets the module's mode. The inference_mode decorators on the
    # functions below also disable the work needed for backpropagation.
    model = build(checkpoint["name"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


def distract(x, gap, rng):
    """Insert gap unrelated writes just before each example's question.

    x contains N rows of L writes and one query. The result has shape
    [N, L+gap+1]. Because the new writes never touch the queried key, both
    the latest and previous values of that key stay exactly the same.
    """
    # Retain the last column as [N,1] to compare it to all gap columns.
    # Queries 34 and 35 both decode to key index 1 (B).
    excluded = (x[:, -1:] - EVENTS) // 2
    # Draw among three possibilities uniformly. To skip B, map [0,1,2]
    # to [0,2,3] by adding one to every index at or above 1. The Boolean
    # comparison contributes 0 or 1 separately for each position and row.
    keys = torch.randint(len(KEYS) - 1, (len(x), gap), generator=rng)
    keys = keys + (keys >= excluded)
    # Use the same key/digit encoding as recall.batch. The original query
    # returns to the last column, where both model types expect to find it.
    values = torch.randint(VALUES, keys.shape, generator=rng)
    return torch.cat([x[:, :-1], keys * VALUES + values, x[:, -1:]], dim=1)


@torch.inference_mode()
def gap_test(model, gap, seed=7331):
    """Measure how well a model remembers through intervening updates.

    Return [latest accuracy, previous accuracy] as fractions on 1,024
    questions. Each starts with 16 writes. gap is the number of additional
    unrelated writes, so the last relevant write is at least gap steps back.
    The two questions can have different numbers of examples.
    """
    if not 0 <= gap <= 256:
        raise ValueError("Gap must be between 0 and 256")
    # Reset both generators on each call. Identical seeds yield identical
    # histories and distractors for all models. Separate generators keep
    # the initial histories independent of the number of distractor draws.
    prefix = torch.Generator().manual_seed(seed)
    noise = torch.Generator().manual_seed(seed + 1)
    hits = torch.zeros(2, dtype=torch.long)
    counts = torch.zeros_like(hits)
    for _ in range(32):
        x, y = batch(32, 16, prefix)
        # Always draw the full 256 extra writes, then take just the first
        # gap of them. The 64-write test thus shares its first 16 extra
        # writes with the 16-write test. This holds the examples fixed as
        # we increase the delay, including across later batches.
        extended = distract(x, 256, noise)
        # Take the prefix plus the requested delay, then restore the query
        # from x. gap=0 reconstructs x exactly. The original y stays valid.
        tokens = torch.cat([extended[:, :16 + gap], x[:, -1:]], dim=1)
        # Count hits and attempts by question kind, as in train.evaluate.
        # Only the delayed tokens reach the model. The answer is used for
        # scoring after the model chooses the highest-scoring digit.
        kind = (x[:, -1] - EVENTS) % 2
        right = model(tokens).argmax(-1) == y
        hits += torch.bincount(kind[right], minlength=2)
        counts += torch.bincount(kind, minlength=2)
    return (hits / counts).tolist()


@torch.inference_mode()
def demo(model, events, key):
    """Ask both questions about one human-readable event sequence.

    For A3 B1 A7 with key A, history is [3, 7]. The network receives two
    rows [3, 9, 7, 32] and [3, 9, 7, 33]. The expected answers are 7 and 3.
    The command line checks that each token is valid and the key occurs twice
    or more. The history list supplies a reference answer only for display.
    """
    history = [int(s[1]) for s in events if s[0] == key]
    tokens = [KEYS.index(s[0]) * VALUES + int(s[1]) for s in events]
    q = EVENTS + 2 * KEYS.index(key)
    # Stack the two questions as one batch. argmax reduces [2,8] scores
    # to two predicted digits. Negative indices -1 and -2 below retrieve
    # the last and second-to-last entries from the reference history.
    predictions = model(torch.tensor([tokens + [q], tokens + [q + 1]])).argmax(-1)
    print(" ".join(events))
    for i, label in enumerate(["latest", "previous"]):
        print(f"{key} {label}: predicted {predictions[i].item()}, expected {history[-1-i]}")


if __name__ == "__main__":
    # With no arguments, run the worked example using the tied model from
    # seed 1. --checkpoint selects another saved run. --gaps switches to
    # generated data, so it does not use a supplied event list or key.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/tied-1.pt"))
    parser.add_argument("--gaps", action="store_true", help="Run the delayed recall test")
    parser.add_argument("--key", choices=KEYS, default="A")
    parser.add_argument("events", nargs="*", default="A3 B1 C4 D2 B6 A7 D5 C0".split())
    args = parser.parse_args()
    torch.set_num_threads(4)
    net = load(args.checkpoint)
    if args.gaps:
        for gap in (0, 16, 64, 256):
            latest, previous = gap_test(net, gap)
            print(f"{gap:3} extra writes  latest {latest:.2%}  previous {previous:.2%}")
    else:
        # Validate before indexing characters or looking up a digit. The
        # second check guarantees that both reference answers exist.
        if any(len(s) != 2 or s[0] not in KEYS or s[1] not in "01234567" for s in args.events):
            parser.error("Use a key A-D followed by a digit 0-7, e.g. A3")
        if sum(s[0] == args.key for s in args.events) < 2:
            parser.error("The queried key must occur at least twice")
        demo(net, args.events, args.key)
