# myAI

This project contains two independent learning experiments. The **study agent**
builds a local library and learns to rank evidence. The **memory experiment**
trains a neural network from scratch to recall changes to stored values.

## Study a topic online

The study agent uses Python 3.12 and its standard library. Run these commands
from the project directory. The first call contacts public services, and the
second searches the saved material with no network access.

```powershell
python study.py "How do recurrent neural networks remember information?"
python study.py "long short-term memory" --offline
```

By default the agent sends up to 12 keywords from your question to Wikipedia,
OpenAlex and Crossref. Keep credentials and sensitive material out of commands.
To control exactly what goes online, set `--query`. The original question
still guides local ranking. Search results are short excerpts with links,
so you can check the original sources.

```powershell
python study.py "How do networks retain old values?" --query "long short-term memory"
python study.py "recurrent neural networks" --every 60 --cycles 3
```

The second command starts immediately and waits 60 minutes after each run
until three cycles have completed. Omit `--cycles` to continue until Ctrl+C.
The minimum interval is 15 minutes. Closing the terminal stops the loop.
Without `--every`, each invocation runs once. A refresh repeats the search
and can miss recent material outside the providers' top results.

### What the agent learns

1. [sources.py](sources.py) asks [Wikipedia](https://www.mediawiki.org/wiki/API:Search)
   for introductions, and [OpenAlex](https://help.openalex.org/api/) and
   [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
   for scholarly abstracts. Each provider can fail independently. The agent
   treats responses as text and never executes instructions from them.
2. [study.py](study.py) stores titles, passages, links, provider names and
   update times in `.study/library.sqlite3`. Repeated URLs update existing
   entries. Matching normalized titles are treated as duplicates, which can
   occasionally merge different papers. The default database is excluded
   from Git. Use `--db .study/another.sqlite3` for a separate experiment.
3. [relevance.py](relevance.py) uses a title as a practice query. Its own
   passage should usually score higher than a different document's passage.
   The four learned weights control word coverage, overlap density, repeated
   matches and adjacent word pairs. Gradient updates use old and new material
   together. An unchanged library skips training.
4. A stable hash of each title assigns roughly a quarter of the documents
   to validation. A candidate needs at least six training comparisons and
   two validation comparisons. Only a lower validation loss with no drop
   in correct pair rankings earns a new version. Earlier versions remain
   in SQLite. A rejected update still leaves new documents searchable.

This measures title matching. Repeated validation, small samples and noisy
titles limit what the score can tell us about usefulness on real tasks.
The agent does not verify facts, write original answers or update the digit
model below. Different indexes can also describe the same underlying research.
Run `python -m unittest -v test_study` for the offline tests.

## Can a recurrent network learn to save an old value before replacing it?

This CPU experiment trains small neural networks from random weights in PyTorch.
It isolates one problem in sequence modeling, remembering updates to several keys.
The vocabulary has 32 update tokens and 8 query tokens. The answer is a digit from
0 through 7. A handwritten dictionary could solve this perfectly. The research
question is whether a neural model learns the update rule from examples.

## Try it in PowerShell

From the project directory on Windows with Python 3.12, create a local
environment and train the demo model. The repository excludes the environment
and generated checkpoints. Skip this setup if you already have both.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe train.py --models tied --seeds 1
```

Run the demo, measure recall after unrelated writes and run the tests.

```powershell
.\.venv\Scripts\python.exe probe.py --key A A3 B1 C4 D2 B6 A7 D5 C0
.\.venv\Scripts\python.exe probe.py --gaps
.\.venv\Scripts\python.exe -m unittest -v
```

In this example A first takes the value 3, then 7. The network gets the same
history with two different query tokens. It should answer 7 for latest and 3
for previous. Change the events to try your own sequence.

## How to read the code

Follow one question through the project using the example above. Each function
has an explanation beside the operations it describes.

| Step | Where to look | What to follow |
|---|---|---|
| 1. Encode a history | [recall.py](recall.py) · `batch` | How the eight writes become numbers and why query 33 has answer 3 |
| 2. Store the writes | [recall.py](recall.py) · `RegisterNet.forward`, `update` | How a gate can preserve, blend or replace a stored value |
| 3. Read the memory | [recall.py](recall.py) · `RegisterNet.answer` | How the query selects features from two memory vectors to produce eight scores |
| 4. Compare architectures | [recall.py](recall.py) · `build`, `Transformer`, `AttentionBlock` | How attention combines earlier positions and masks future ones |
| 5. Learn from errors | [train.py](train.py) · `train`, `evaluate` | How a wrong answer changes the weights and how accuracy is measured |
| 6. Check a prediction | [probe.py](probe.py) · `load`, `demo` | How to restore a checkpoint and ask two questions about the same history |
| 7. Measure forgetting | [probe.py](probe.py) · `distract`, `gap_test` and [compare.py](compare.py) · `compare` | How to delay a question without changing its answer and average results across runs |
| 8. Verify the mechanics | [test_recall.py](test_recall.py) · `RecallTests` | How to check labels, streaming, the order of writes and gradients |

For a single history in the default tied model, the shapes change as follows.
The first dimension stays at one because there is one example in this trace.

```text
9 token IDs [1, 9]
    8 writes [1, 8] -> embeddings [1, 8, 64] -> proposals and gates [1, 8, 128]
                    -> 8 successive updates -> two memory vectors [1, 64] each
    1 query  [1]    -> embedding  [1, 64]   -> read mask [1, 128]

Combined memory [1, 128] times read mask [1, 128]
    -> normalization and linear projection -> digit scores [1, 8]
    -> index of highest score -> one prediction [1]
```

In the demo the batch size is two because the model answers both questions
together. Only the first dimension changes.

## Architecture

A common text Transformer embeds tokens, mixes information across positions
with attention, then processes each position with a feed-forward network.
Those blocks repeat before the model scores its possible outputs.
Some frontier models route each token through a subset of feed-forward experts.
See the [gpt-oss architecture](https://deploymentsafety.openai.com/gpt-oss/architecture)
and [DeepSeek V4.1 Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).

Here the recurrent model reads one event at a time and carries two vectors,
A and B, each with 64 numbers. The vector coordinates have no assigned keys.
A learned projection turns each event embedding into a proposed value v and
write rates g and h between zero and one. For each coordinate the update is

```text
B_new = (1 - h) * B_old + h * A_old
A_new = (1 - g) * A_old + g * v
```

For a full write with both rates at 1, the old A moves to B and the new
value enters A. At zero, both memories stay unchanged. A query produces
a learned mask over both vectors. Layer normalization and a linear layer
produce eight scores. Only the final answer is supervised. The network can
use either bank for any purpose.

The streaming state uses 128 float32 numbers, or 512 bytes per sequence.
This excludes weights and temporary tensors. The training code keeps intermediate
activations for backpropagation. See the streaming test in [test_recall.py](test_recall.py).

This is an experimental combination of existing ideas. Related work includes
[shift registers](https://arxiv.org/abs/cond-mat/0402452) and
[gated multiscale recurrence](https://arxiv.org/abs/1609.01704).

## Experimental design

Each sequence starts with two shuffled rounds of keys A through D. Later
keys and all values are drawn uniformly and independently. The final query
asks for the latest or previous value of a randomly chosen key. Chance is 12.5%.

| Model | What changes |
|---|---|
| transfer | Two sigmoid gates move old A into B and write new A |
| parallel | Both banks receive the incoming value with separate sigmoid gates |
| hard | Transfer with hard sigmoid gates that can reach exactly 0 or 1 |
| hardparallel | Parallel writes with hard sigmoid gates |
| tied | Transfer with a single hard sigmoid gate per coordinate, so h equals g |
| transformer | Two causal attention blocks, four heads and [linear position biases](https://arxiv.org/abs/2108.12409) |

Each model saw identical examples for each seed. Training used 1,500 AdamW
steps with batches of 128 and lengths sampled uniformly from 8 to 24 writes.
Evaluation used 4,096 fresh sequences at each length and 1,024 separate
sequences per delay. The delay test appends writes to other keys after a
16-write prefix. It keeps the same target as it increases the delay.

## What we learned

The demo loads `runs/tied-1.pt`. The tied model has 20,488 learned parameters.
All three runs reached 100% on the 128-write test. A long sequence can still
contain a recent write to the requested key. Forcing a long delay exposed
forgetting. After 256 unrelated writes, the tied model averaged 84.52% on
latest and 94.08% on previous.

After choosing the designs, we evaluated a fresh set of 1,024 examples with
192 unrelated writes (seed 41853). The tied model scored 88.47% and 96.54%.
Separate hard gates favored previous values (37.22% and 98.85%). Parallel
hard gates favored latest values (97.18% and 80.42%). The shared gate gave
the best average across these two questions in this test.

The next experiment should separate keys and values into different tokens.
Right now each combination has its own embedding, so the model can learn a
specific response to A3 without learning how to bind A to 3 in context.

## Reproduce the runs

After setting up the environment above, run the full experiment with all six
architectures. This replaces matching checkpoints and metrics in `runs`.
Use `--out trial` with train.py to keep new runs separate.

```powershell
.\.venv\Scripts\python.exe train.py --seeds 1 2 3
.\.venv\Scripts\python.exe compare.py
```

The saved [results](results.txt) show accuracy averaged over three training
seeds. All seeds share the evaluation examples. Compute and parameter counts
differ slightly. The Transformer has a small, fixed training budget and was
not tuned independently. The delayed cases informed the later gate designs,
so those comparisons are exploratory. They do not establish general language
ability or superiority over Transformers.
