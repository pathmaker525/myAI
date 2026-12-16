"""Learn to rank stored passages using their titles as practice questions.

The training signal is deliberately limited. A title usually describes its
own abstract better than a different one. This can teach the ranker which
word matches matter. It cannot certify any statement in an abstract.
"""
import hashlib
import math
import re
from collections import Counter


STOP = set("""a an and are as at be by can do does for from how i in into is it
of on or that the their this to what when where which who why with would please
research study explain tell me about learn give find out work works""".split())
INITIAL = (1.0, 0.5, 0.5, 0.5)


def terms(text):
    """Keep ordered keywords so we can also score adjacent word pairs."""
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in STOP]


def features(query, passage):
    """Produce four bounded match signals for training and live retrieval."""
    wanted = set(query)
    if not wanted or not passage:
        return (0., 0., 0., 0.)
    counts = Counter(passage)
    common = wanted.intersection(counts)
    pairs = set(zip(query, query[1:]))
    matches = pairs.intersection(zip(passage, passage[1:]))
    # Coverage rewards answering every part of a task. Density favors
    # focused texts. Repetitions saturate at three to limit keyword spam.
    # The last feature distinguishes phrases such as "neural network".
    return (len(common) / len(wanted),
            len(common) / math.sqrt(len(wanted) * len(counts)),
            sum(min(3, counts[w]) for w in common) / (3 * len(wanted)),
            len(matches) / max(1, len(pairs)))


def dot(weights, vector):
    return sum(a * b for a, b in zip(weights, vector, strict=True))


def examples(records):
    """Make practice comparisons within two separate groups of documents.

    Split by normalized title so repeat imports of a paper stay on the
    same side. The validation texts never supply training negatives either.
    """
    groups = [[], []]
    for doc in records:
        title = terms(doc.title)
        digest = hashlib.sha256(" ".join(title).encode()).digest()
        groups[int(digest[0] < 64)].append((title, terms(doc.body)))

    def comparisons(group):
        # Compare each title against up to four other bodies. A positive
        # dot product with this difference means we ranked its own higher.
        for i, (query, body) in enumerate(group):
            positive = features(query, body)
            for offset in range(1, min(len(group), 5)):
                other = group[(i + offset) % len(group)][1]
                negative = features(query, other)
                yield tuple(p - n for p, n in zip(positive, negative))

    return [list(comparisons(group)) for group in groups]


def loss(weights, comparisons):
    """Mean pairwise logistic loss. A larger correct margin lowers the loss."""
    return sum(math.log1p(math.exp(-dot(weights, x))) for x in comparisons) / len(comparisons)


def improve(weights, records):
    """Propose a small gradient update and keep it only if validation improves.

    Replay earlier documents with the new ones. The old model stays active
    when there is too little evidence or the candidate fails either check.
    """
    train, validation = examples(records)
    if len(train) < 6 or len(validation) < 2:
        return weights, "Waiting for more distinct training and validation material."
    candidate = weights
    for _ in range(12):
        # For loss log(1 + exp(-w*x)), the negative gradient is
        # x / (1 + exp(w*x)). Ambiguous and wrong pairs get larger updates.
        grad = [0.] * len(weights)
        for x in train:
            multiplier = 1 / (1 + math.exp(dot(candidate, x)))
            for j, value in enumerate(x):
                grad[j] += multiplier * value
        candidate = tuple(max(0., min(6., w + g / len(train)))
                          for w, g in zip(candidate, grad))
    before, after = loss(weights, validation), loss(candidate, validation)
    wins = lambda w: sum(dot(w, x) > 0 for x in validation)
    accept = after < before - 1e-6 and wins(candidate) >= wins(weights)
    detail = (f"{len(train)} training, {len(validation)} validation pairs. "
              f"Validation loss {before:.5f} -> {after:.5f}. "
              f"Correct pairs {wins(weights)} -> {wins(candidate)}.")
    return (candidate if accept else weights), detail


def rank(task, records, weights, limit):
    """Find relevant documents, then show a short verbatim passage for each."""
    query = terms(task)
    results = []
    for doc in records:
        title = features(query, terms(doc.title))
        body = features(query, terms(doc.body))
        # Title overlap is a separate prior. It does not enter training,
        # where matching a title against itself would give away the answer.
        if max(title[0], body[0]) < 0.25:
            continue
        score = dot(weights, body) + 1.5 * title[0]
        sentences = re.split(r"(?<=[.!?])\s+", doc.body)
        sentence = max(sentences, key=lambda s: dot(weights, features(query, terms(s))))
        words = sentence.split()
        excerpt = " ".join(words[:24]) + ("..." if len(words) > 24 else "")
        results.append((score, doc, excerpt))
    results.sort(key=lambda result: result[0], reverse=True)
    # Reserve room for a second provider when it has a relevant result.
    if results and limit > 1:
        for i, (_, doc, _) in enumerate(results):
            if doc.provider != results[0][1].provider:
                results.insert(1, results.pop(i))
                break
    return results[:limit]
