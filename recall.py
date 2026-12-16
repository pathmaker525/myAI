"""Learn to retrieve the latest or previous value for a named key.

Start with batch() to see the question each network must answer. Then follow
RegisterNet.forward() into update() and answer(). Transformer.forward() takes
the same input and returns the same type of scores using a different mechanism.

Shape notation throughout this file
    N = number of independent examples in one batch
    L = number of writes per example
    T = L + 1 positions, counting the final question
    D = number of learned features per token (the model width)

For example, [N, T, D] means one length-D vector at each position of each
example. Index -1 selects the last item on an axis. A dimension argument of
-1 tells a tensor operation to work along the last axis.
"""
import torch
from torch import nn
from torch.nn import functional as F


# Token IDs are addresses in an embedding table. For key index k and digit v,
# the write ID is 8*k + v. A0 through A7 occupy 0..7, B0 through B7 occupy
# 8..15, and so on. The model sees B3 as a single token (11). It must learn
# associations between different tokens that share a key or a digit.
KEYS = "ABCD"
VALUES = 8
EVENTS = len(KEYS) * VALUES
# The last eight IDs are questions. Each key gets two consecutive IDs, with
# latest first and previous second. A gets 32 and 33, B gets 34 and 35.
# The output has only eight classes because the answer is always a digit.
VOCAB = EVENTS + 2 * len(KEYS)


def batch(size, length, rng):
    """Generate a batch of histories with a single question at the end.

    size and length specify N and L. The caller supplies a torch.Generator
    so it can reproduce the same examples across different architectures.
    Returns integer tensors tokens [N, L+1] and answers [N]. Only tokens are
    passed into the network. The training loop uses answers to score it.

    Worked row, using zero-based positions
        writes     A3 B1 C4 D2 B6 A7 D5 C0
        token IDs   3  9 20 26 14  7 29 16
        query ID   33 asks for the previous value of A
        answer      3, since A7 was the latest and A3 came before it
    """
    k = len(KEYS)
    if length < 2 * k:
        raise ValueError("Need at least two writes per key")
    # Sorting random scores returns the indices in a random order. Each row
    # contains every key index once per round. Flatten just the last two axes
    # to make [N, 2*k]. Two rounds guarantee that "previous" always exists.
    rounds = torch.rand(size, 2, k, generator=rng).argsort(-1).flatten(1)
    # Additional writes independently choose any key, including the same key
    # twice in a row. At the minimum length, tail has zero columns.
    tail = torch.randint(k, (size, length - 2 * k), generator=rng)
    keys = torch.cat([rounds, tail], dim=1)
    # Values are independent of keys. Consecutive writes can repeat a digit.
    # "Previous" means the preceding write, even if its value is unchanged.
    values = torch.randint(VALUES, keys.shape, generator=rng)
    # Local query numbers 0..7 encode both key (integer division by 2)
    # and question kind (remainder modulo 2). Keeping shape [N, 1] lets us
    # compare each row's key against all L positions by broadcasting.
    query = torch.randint(2 * k, (size, 1), generator=rng)
    events = keys * VALUES + values
    tokens = torch.cat([events, EVENTS + query], dim=1)

    # Compute the correct answer directly from the data. In the worked row
    # positions is [0, -1, -1, -1, -1, 5, -1, -1]. A missing match scores
    # below every valid position. topk therefore returns indices [5, 0],
    # ordered from most recent to second most recent, regardless of digit.
    positions = torch.where(keys == query // 2, torch.arange(length), -1)
    indices = positions.topk(2).indices
    # gather looks up columns independently in each row. The first lookup
    # returns [7, 3]. The second selects column 1 for "previous", giving [3].
    # squeeze(1) removes only that singleton axis, preserving N even at N=1.
    answers = values.gather(1, indices).gather(1, query % 2).squeeze(1)
    return tokens, answers


class RegisterNet(nn.Module):
    """A recurrent model with two memory vectors per sequence.

    The parameters are shared across examples and learned during training.
    The state (a, b) is temporary data for one batch of histories. It starts
    at zero unless the caller continues a history by passing a previous state.
    Lowercase a and b are bank names, unrelated to the input keys A and B.

    No coordinate is assigned to any key. Each event proposes a vector and
    controls how much each coordinate changes. The model learns those choices
    through the error on its final prediction. The gates see the event alone,
    so the same event always produces the same gate settings for fixed weights.
    The updated memories still depend on everything they previously contained.
    """

    def __init__(self, width=64, transfer=True, hard=False, tied=False):
        """Create layers once so all time steps reuse the same weights.

        width sets the number of coordinates in each bank. transfer selects
        whether b receives old a or the incoming proposal. hard selects a
        gate function that can fully close or open. tied shares a single
        rate between both updates at each coordinate of each event.
        """
        super().__init__()
        self.transfer = transfer
        self.hard = hard
        self.tied = tied
        # A table of 40 learned vectors. Write tokens and query tokens look
        # up different rows, even though they use the same embedding layer.
        self.embedding = nn.Embedding(VOCAB, width)
        # A linear layer computes a learned weighted sum plus a bias for
        # each output coordinate. Pack the proposal and one or two sets of
        # gate inputs into a single projection for all writes in the batch.
        self.write = nn.Linear(width, (2 if tied else 3) * width)
        # Reading uses a separate projection. Its 2*D outputs give the
        # question one mask value for each coordinate of the combined state.
        self.read = nn.Linear(width, 2 * width)
        # Normalize the 2*D features within each example, then score digits
        # 0..7. The scores (logits) are unrestricted real numbers.
        self.output = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, VALUES))

    def update(self, events, state=None):
        """Process write IDs [N, L] and return two [N, D] state tensors.

        To stream a long history, call update(chunk, state) repeatedly in
        order, preserving the row order across chunks. With D=64, the two
        float32 vectors take 2*64*4 = 512 bytes per example. This counts only
        the carried state. Projected events and training gradients use extra
        space that depends on the number of positions processed at once.
        """
        width = self.embedding.embedding_dim
        # All events can be embedded and projected together because these
        # two operations do not depend on state. The ellipsis preserves the
        # batch and time axes. Split the final feature axis into proposal
        # inputs x [N,L,D] and gate inputs [N,L,D] or [N,L,2*D].
        projected = self.write(self.embedding(events))
        x, gates = projected[..., :width], projected[..., width:]

        # Each gate is a fraction of a proposed change. Ordinary sigmoid
        # approaches 0 and 1 smoothly. Hard sigmoid clips z/6 + 0.5 into
        # [0, 1]. At z <= -3 the coordinate is preserved exactly, and at
        # z >= 3 it is fully replaced. Between those limits it can blend.
        # Beyond the limits its gradient with respect to z is zero.
        rates = F.hardsigmoid(gates) if self.hard else gates.sigmoid()
        # In the tied version both names reference the same tensor. In the
        # other versions each half of the feature axis holds a separate rate.
        g, h = (rates, rates) if self.tied else rates.chunk(2, dim=-1)
        if state is None:
            # Match the proposal's device and numeric type. Sharing the zero
            # tensor is safe because lerp below creates new tensors at each step.
            a = b = x.new_zeros(x.size(0), x.size(-1))
        else:
            a, b = state

        # tanh bounds every proposed value to [-1, 1]. unbind(1) splits the
        # time axis into L tensors of shape [N, D]. zip gives us the proposal
        # and both gates for one step. All N histories advance together.
        for value, write, save in zip(x.tanh().unbind(1), g.unbind(1), h.unbind(1)):
            # lerp(old, source, rate) = old + rate * (source - old).
            # Update b first so transfer can save a before a changes.
            # For a single coordinate with a=0.8, b=-0.2, value=0.4 and
            # both gates at 0.5, transfer gives b=0.3 and then a=0.6.
            # Reversing the lines would use the new a and give b=0.2.
            # The parallel control instead blends value straight into b,
            # giving b=0.1. This tests how much the transfer path helps.
            b = torch.lerp(b, a if self.transfer else value, save)
            a = torch.lerp(a, value, write)
        return a, b

    def answer(self, state, query):
        """Use one query ID per example [N] to return digit scores [N, 8].

        Concatenation places a and b side by side. The query-dependent mask
        scales each of the 2*D coordinates independently. Its entries need
        not sum to one. A query can draw evidence from both banks at once.
        Reading leaves the state intact, so another query can reuse it.
        """
        mask = self.read(self.embedding(query)).sigmoid()
        return self.output(mask * torch.cat(state, dim=-1))

    def forward(self, tokens):
        """Define what PyTorch runs when training code calls model(tokens).

        All columns except the last are writes. Holding back the last column
        prevents the question from changing the memory it is meant to read.
        """
        return self.answer(self.update(tokens[:, :-1]), tokens[:, -1])


class AttentionBlock(nn.Module):
    """Mix information across positions, then transform each position locally.

    The input and output both have shape [N, T, D], so several blocks can be
    stacked. Causal means a position can read itself and earlier positions
    only. This lets the final question read all the writes while preventing
    the earlier writes from seeing the question.
    """

    def __init__(self, width):
        """Use four attention heads, each with width/4 features."""
        super().__init__()
        # Normalize each position's D features before attention. One linear
        # map calculates three vectors per position. A query describes what
        # to look for, a key describes what a position offers, and a value
        # carries the information to retrieve. These attention keys are
        # learned vectors, separate from the task's literal keys A through D.
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        # Mix the four heads back together. The feed-forward network then
        # acts on each position separately with the same learned weights.
        # It expands to 2*D, applies the nonlinear GELU activation and
        # contracts to D so its output can be added back to its input.
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))
        # A fixed slope per head gives different preferences for recency.
        # Buffers follow the model between devices and appear in checkpoints,
        # while the optimizer updates only parameters. Shape [4,1,1] lets
        # each slope multiply the entire [T,T] distance matrix below.
        self.register_buffer("slopes", torch.tensor([1., .25, .0625, .015625])[:, None, None])

    def forward(self, x):
        """Run causal self-attention and the position-wise feed-forward layer."""
        n, t, d = x.shape
        pos = torch.arange(t, device=x.device)
        # Row i is the position reading, column j is the one being read.
        # offset[i,j] = j - i. At row 2 of four positions the offsets are
        # [-2, -1, 0, 1]. The first head adds [-2, -1, 0, -infinity] to
        # its raw attention scores. Future positions get zero probability
        # after softmax. Smaller slopes penalize distant history less.
        offset = pos[None, :] - pos[:, None]
        bias = (self.slopes * offset).masked_fill(offset > 0, -torch.inf)

        # [N,T,3*D] -> [N,T,3,4,D/4] -> [3,N,4,T,D/4]. Moving the axis of
        # length three to the front lets Python unpack q, k and v. Each has
        # shape [N,4,T,D/4]. For D=36 one head works with nine features.
        q, k, v = self.qkv(self.norm(x)).view(n, t, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
        # For each head, compute softmax(q @ k.T / sqrt(D/4) + bias) @ v,
        # where transpose swaps the last two axes. Scaling controls the
        # magnitude of the dot products. The softmax gives a distribution
        # over allowed source positions for each destination. This explicit
        # bias matrix grows as T squared, even when the head count is fixed.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        # Move time before heads, then combine the four head outputs into D
        # features per position. Both additions are residual connections.
        # They preserve a direct path for information and gradients while
        # each learned component supplies a correction to its input.
        x = x + self.project(y.transpose(1, 2).reshape(n, t, d))
        return x + self.ff(x)


class Transformer(nn.Module):
    """Two-block comparison model for the same eight-way classification task."""

    def __init__(self, width=36):
        """Keep the parameter count near that of the recurrent models.

        The two AttentionBlock instances have independent weights. Their
        width must be divisible by four because each uses four equal heads.
        """
        super().__init__()
        self.layers = nn.Sequential(nn.Embedding(VOCAB, width),
                                    AttentionBlock(width), AttentionBlock(width))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VALUES))

    def forward(self, tokens):
        """Process all positions but classify only the final query vector.

        The query starts as a learned embedding. By the end of the second
        block it can contain context from all preceding writes. Selecting
        [:, -1] changes [N,T,D] to [N,D] before the eight-class output layer.
        """
        return self.output(self.layers(tokens)[:, -1])


def build(name):
    """Translate a training option or saved checkpoint name into a network.

    transfer and parallel use smooth gates. hard and hardparallel repeat
    those two designs with hard sigmoid gates. tied shares the transfer
    gate with the write gate and therefore has fewer parameters. Comparing
    tied with hard changes both gate sharing and parameter count.

    Construction alone creates random weights. probe.load() restores the
    trained parameters after creating an instance with the matching layout.
    """
    if name == "tied":
        return RegisterNet(hard=True, tied=True)
    if name == "transformer":
        return Transformer()
    if name in ("transfer", "parallel", "hard", "hardparallel"):
        return RegisterNet(transfer=name in ("transfer", "hard"), hard=name.startswith("hard"))
    raise ValueError(f"Unknown model: {name}")
