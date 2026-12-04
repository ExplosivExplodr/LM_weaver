# ========================================== #
#              LM MODEL DEFINITION           #
# ========================================== #
# This is the one and only definition of the network. Both trainer.py and
# loader.py import it, so a model trained by one is always loadable by the
# other -- there is no second copy of these classes to drift out of sync.
#
# Everything that defines the architecture's *shape* lives in ModelConfig,
# which is saved inside every checkpoint. Change the numbers to scale the
# model up or down; nothing else in the code needs to change.
import math
import re
from dataclasses import asdict, dataclass, fields, replace

import torch
import torch.nn as nn
from torch.nn import functional as F

from .bpe_train import count_pairs_parallel


@dataclass(frozen=True)
class ModelConfig:
    """The architecture of the network. Saved verbatim in each checkpoint."""

    vocab_size: int = 44  # number of distinct characters (set from data)
    block_size: int = 64  # characters of context the model sees at once
    n_embd: int = 128  # width of the residual stream
    n_head: int = 4  # attention heads per block; must divide cleanly n_embd
    n_layer: int = 4  # stacked transformer blocks
    dropout: float = 0.1
    bias: bool = True  # bias terms in the block Linears and LayerNorms
    bias_head: bool = False  # bias in the per-head key/query/value projections
    bias_head_out: bool = True  # bias on the output projection (lm_head)
    # Tie the output projection to the token embedding. Off by default because
    # this architecture is trained per-character on a small corpus: tying forces
    # p(next) to be an inner product with the *input* embedding, which destroys
    # an already-trained model (measured loss 0.14 -> 46.7 on this dataset).
    tie_embeddings: bool = False
    act: str = "gelu"  # feedforward activation: "gelu" or "relu"
    residual_dropout: bool = False  # dropout on each residual add in a Block
    # --- modern architecture switches -------------------------------------
    # All of these default to the legacy behaviour so checkpoints trained
    # before they existed (example.pth, multilayer-small.pt) still load and
    # produce byte-identical output. Turn them on for new models only.
    pos_emb: str = "learned"  # "learned" (absolute table) or "rope"
    rope_base: float = 10000.0  # RoPE frequency base
    fused_attention: bool = False  # one QKV matmul + scaled_dot_product_attention
    mlp: str = "mlp"  # "mlp" (Linear-act-Linear) or "swiglu"
    qk_norm: bool = False  # RMSNorm on q and k before attention, stabilises depth

    def __post_init__(self):
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_layer < 0:
            raise ValueError(f"n_layer must be >= 0, got {self.n_layer}")
        if self.act not in ("gelu", "relu"):
            raise ValueError(f"act must be 'gelu' or 'relu', got {self.act!r}")
        if self.pos_emb not in ("learned", "rope"):
            raise ValueError(f"pos_emb must be 'learned' or 'rope', got {self.pos_emb!r}")
        if self.mlp not in ("mlp", "swiglu"):
            raise ValueError(f"mlp must be 'mlp' or 'swiglu', got {self.mlp!r}")
        if self.rope_base <= 0:
            raise ValueError(f"rope_base must be > 0, got {self.rope_base}")
        if self.pos_emb == "rope" and (self.n_embd // self.n_head) % 2 != 0:
            # RoPE rotates pairs of dimensions within each head.
            raise ValueError(
                f"pos_emb='rope' needs an even head size, got "
                f"{self.n_embd // self.n_head} (n_embd {self.n_embd}, "
                f"n_head {self.n_head})"
            )
        if self.qk_norm and not self.fused_attention:
            # The legacy per-head path has no place to apply it.
            raise ValueError("qk_norm requires fused_attention=True")

    def replace(self, **changes):
        """Return a copy with some fields changed, re-validated."""
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Rebuild from a checkpoint dict, ignoring unknown/future keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def count_parameters(model):
    """Number of parameters. Tied weights are counted once."""
    return sum(p.numel() for p in model.parameters())


def transformer_flops_per_token(config):
    """Rough forward FLOPs per token (~2 * params + attention terms)."""
    params = count_parameters(ScratchLanguageModel(config))
    attention = config.n_layer * 12 * config.block_size * config.n_embd
    return 2 * params + attention


def make_layer_norm(config):
    """LayerNorm whose bias can be disabled.

    nn.LayerNorm gained a `bias` argument in torch 2.1, so set the attribute
    directly instead of passing it -- this keeps the module loadable by older
    PyTorch versions.
    """
    layer_norm = nn.LayerNorm(config.n_embd)
    if not config.bias:
        layer_norm.bias = None
    return layer_norm


def build_rope_cache(block_size, head_size, base, device=None, dtype=torch.float32):
    """Precompute cos/sin tables for rotary position embeddings.

    Returns (cos, sin), each of shape (block_size, head_size // 2). Standard
    RoPE: dimension pairs (2i, 2i+1) are rotated by an angle that grows with
    position at a frequency that decays with i. This is computed once and
    reused for every forward pass -- there is nothing to learn.
    """
    half = head_size // 2
    # inv_freq[i] = base ** (-2i / head_size), the classic 1/tau_i schedule.
    inv_freq = base ** (-torch.arange(half, device=device, dtype=torch.float32) * 2.0
                         / head_size)
    positions = torch.arange(block_size, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (block_size, half)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x, cos, sin):
    """Rotate a (B, n_head, T, head_size) tensor by the cached angles."""
    T = x.size(-2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    # Split the last dim into even/odd elements: (..., half, 2) -> two views.
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    # The standard rotation, expressed on real tensors instead of complex ones.
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2)


class RMSNorm(nn.Module):
    """Root-mean-square LayerNorm: no mean subtraction, no bias.

    Cheaper than LayerNorm and, with qk_norm, the usual modern choice for
    keeping attention logits in a sane range at depth.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Normalise by RMS only; the sign of the activations is preserved.
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


class Head(nn.Module):
    """One causal self-attention head."""

    def __init__(self, config):
        super().__init__()
        head_size = config.n_embd // config.n_head
        self.key = nn.Linear(config.n_embd, head_size, bias=config.bias_head)
        self.query = nn.Linear(config.n_embd, head_size, bias=config.bias_head)
        self.value = nn.Linear(config.n_embd, head_size, bias=config.bias_head)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "tril", torch.tril(torch.ones(config.block_size, config.block_size))
        )

    def forward(self, x):
        B, T, C = x.shape
        # a context longer than block_size would leave part of the sequence
        # unmasked, letting the model peek at future characters.
        if T > self.tril.size(0):
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.tril.size(0)}"
            )
        k, q, v = self.key(x), self.query(x), self.value(x)
        # Scale by the per-head size (32 here), not the embedding width. This
        # matches the original model; using C**-0.5 would change the softmax
        # temperature and break previously trained checkpoints.
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        return self.dropout(wei) @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = nn.ModuleList([Head(config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        act = {"gelu": nn.GELU(), "relu": nn.ReLU()}[config.act]
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            act,
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class FusedAttention(nn.Module):
    """Multi-head attention as one QKV matmul plus fused SDPA.

    Replaces n_head separate Heads + torch.cat. Mathematically equivalent to
    MultiHeadAttention for the same weights, but it hits a single fused
    kernel that Blackwell tensor cores handle far better, and it can consume
    a Flash-Attention backend instead of materialising a T x T matrix.
    """

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        # One projection producing q, k and v together: (n_embd -> 3 * n_embd).
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias_head)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.dropout_p = config.dropout
        self.dropout = nn.Dropout(config.dropout)
        self.qk_norm = config.qk_norm
        if self.qk_norm:
            # Separate norms per head dimension, applied before RoPE.
            self.q_norm = RMSNorm(self.head_size)
            self.k_norm = RMSNorm(self.head_size)
        self.rope = config.pos_emb == "rope"
        if self.rope:
            # cos/sin are constants, not learned; registered so they follow
            # the model to whatever device it lives on.
            cos, sin = build_rope_cache(
                config.block_size, self.head_size, config.rope_base
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        # (B, T, 3C) -> (B, T, 3, n_head, head_size) -> three (B, n_head, T, hd).
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_size)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope:
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)

        # is_causal builds the triangular mask inside the kernel, so no
        # block_size x block_size tensor is allocated here.
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.dropout(self.proj(out))


class SwiGLU(nn.Module):
    """Gated feedforward: (Swish(xW1) * xW3) W2.

    Same parameter count as a 4x MLP when the hidden width is set to 8/3 x
    n_embd, but the multiplicative gate gives noticeably better quality per
    parameter. This is the MLP used by Llama-class models.
    """

    def __init__(self, config):
        super().__init__()
        hidden = int(8 * config.n_embd / 3)
        # Round up to a multiple of 8 for tensor-core friendly shapes.
        hidden = 8 * ((hidden + 7) // 8)
        self.w1 = nn.Linear(config.n_embd, hidden, bias=False)  # gate path
        self.w3 = nn.Linear(config.n_embd, hidden, bias=False)  # value path
        self.w2 = nn.Linear(hidden, config.n_embd, bias=False)  # down projection
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    """Pre-norm transformer block: attention then feedforward, both residual."""

    def __init__(self, config):
        super().__init__()
        self.residual_dropout = config.residual_dropout
        # Choose attention and MLP implementations once, at build time.
        if config.fused_attention:
            self.sa = FusedAttention(config)
        else:
            self.sa = MultiHeadAttention(config)
        if config.mlp == "swiglu":
            self.ffwd = SwiGLU(config)
        else:
            self.ffwd = FeedForward(config)
        self.ln1 = make_layer_norm(config)
        self.ln2 = make_layer_norm(config)
        # A separate dropout on the residual adds (as in the original model).
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # Each sub-layer reads the running residual stream, and the
        # feedforward must see the attention output -- so add sa before ffwd.
        x = x + self.sa(self.ln1(x))
        ffwd = self.ffwd(self.ln2(x))
        if self.residual_dropout:
            ffwd = self.dropout(ffwd)
        return x + ffwd


class TiedLinear(nn.Module):
    """A Linear layer that reuses another module's weight (weight tying).

    The weight is not registered here, so it appears in state_dict() only once
    -- under the embedding -- and older PyTorch versions load it cleanly.
    """

    def __init__(self, weight):
        super().__init__()
        # Bypass nn.Module.__setattr__ so the shared tensor is NOT registered
        # here; it stays registered once, on the embedding that owns it.
        object.__setattr__(self, "weight", weight)

    def forward(self, x):
        return F.linear(x, self.weight)


class ScratchLanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        # With RoPE the positions are rotated into q/k instead, so the learned
        # absolute table is not built at all -- that is the whole parameter win.
        self.use_rope = config.pos_emb == "rope"
        if not self.use_rope:
            self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = make_layer_norm(config)
        if config.tie_embeddings:
            # Optional weight tying: saves vocab_size * n_embd parameters.
            self.lm_head = TiedLinear(self.token_embedding_table.weight)
        else:
            self.lm_head = nn.Linear(
                config.n_embd, config.vocab_size, bias=config.bias_head_out
            )

        self.apply(self._init_weights)
        # GPT-2 trick: scale down residual projections so the residual stream
        # does not blow up as depth increases. Match parameter names by suffix
        # rather than one exact string, because the legacy MLP (ffwd.net.2) and
        # SwiGLU (ffwd.w2) name their output layer differently -- a single
        # name check would silently skip SwiGLU and destabilise deep models.
        std = 0.02 / math.sqrt(2 * max(config.n_layer, 1))
        residual_suffixes = ("sa.proj.weight", "ffwd.net.2.weight", "ffwd.w2.weight")
        for name, param in self.named_parameters():
            if name.endswith(residual_suffixes):
                nn.init.normal_(param, mean=0.0, std=std)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self):
        return count_parameters(self)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        # Positions beyond block_size have no embedding, and the causal mask
        # can't cover them -- so fail loudly instead of leaking future tokens.
        if T > self.config.block_size:
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.config.block_size}"
            )
        x = self.token_embedding_table(idx)
        if not self.use_rope:
            x = x + self.position_embedding_table(torch.arange(T, device=idx.device))
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        loss = None
        if targets is not None:
            # ignore_index=-1 lets callers mask out target positions.
            # reshape, not view: token slices come from a mmap-backed store and
            # can be non-contiguous, which view() rejects (it happened to pass
            # only on MPS).
            loss = F.cross_entropy(
                logits.reshape(B * T, -1), targets.reshape(B * T),
                ignore_index=-1,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 stop_on=None, tokenizer=None, stop_ids=None):
        """Autoregressively extend idx (B, T) to (B, T + max_new_tokens).

        temperature: 0 means greedy; <1 is more conservative; >1 is wilder.
        top_k: sample only among the k most likely characters (0 = disabled).
        stop_on: optional string. Generation stops as soon as the *newly
            generated* text contains it. Requires `tokenizer` to decode.
            This is what keeps a chat model from narrating the next turn: the
            blank line that ends a reply is a reliable stop signal, whereas
            waiting for a following "User:" is not.
        stop_ids: optional collection of token ids that end the reply. A chat
            checkpoint uses this instead of `stop_on`, because its turn markers
            are single ids: checking them costs one set lookup per token, while
            re-decoding the whole reply every step costs more the longer the
            reply gets.
        """
        stop_set = set(stop_ids) if stop_ids else None
        generated = []
        for _ in range(max_new_tokens):
            # Crop to the last block_size tokens: all the model can see.
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # predictions for the next character
            if temperature == 0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                # top_k <= 0 means "no filtering" (topk(0) would return nothing).
                if top_k is not None and top_k >= 1:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits[logits < values[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            token = int(next_token[0, 0])
            if stop_set is not None and token in stop_set:
                break
            idx = torch.cat((idx, next_token), dim=1)
            if stop_on and tokenizer is not None:
                generated.append(token)
                if len(generated) >= len(stop_on) and stop_on in tokenizer.decode(
                    generated
                ):
                    break
        return idx


# ----------------------------------------------------------------------------
# Tokenizer: character level. Kept with the model so the checkpoint carries
# everything needed to encode/decode its own text.
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Tokenizer: subword BPE. Kept with the model so the checkpoint carries
# everything needed to encode/decode its own text.
# Chunking rule, verified against the original character loop:
#   * a word keeps the single whitespace character that precedes it (" a" is
#     one chunk);
#   * any further whitespace in that run stands alone ('a  b' -> 'a' | ' ' | ' b');
#   * a trailing run has no word to lead, so each of its characters stands
#     alone ('a  ' -> 'a' | ' ' | ' ').
# Built from whitespace/non-whitespace runs, which avoids the per-character
# Python loop that used to dominate vocab training.
_RUN = re.compile(r"\s+|\S+")


def _word_chunks(text):
    """Split `text` into BPE training chunks. See the rule above."""
    pieces = []
    pending_lead = None  # the whitespace char that will lead the next word
    for match in _RUN.finditer(text):
        run = match.group()
        if not run[0].isspace():
            if pending_lead is not None:
                pieces.append(pending_lead + run)
                pending_lead = None
            else:
                pieces.append(run)
        elif match.end() == len(text):
            pieces.extend(run)              # trailing: every char stands alone
        else:
            pieces.extend(run[:-1])         # extras stand alone
            pending_lead = run[-1]          # the last one leads the next word
    if pending_lead is not None:
        pieces.append(pending_lead)
    return pieces



# ----------------------------------------------------------------------------
class BPETokenizer:
    """Byte-level BPE with byte-pair fallback safety.

    This is a standard byte-level BPE: text is encoded as UTF-8 bytes, and the
    most frequent adjacent pair is merged repeatedly until `vocab_size` tokens
    exist. Because every byte is representable in the base vocabulary, *any*
    input can be encoded -- there is no "unknown character" path at all, which
    is the main behavioural difference from CharTokenizer.

    Byte-level design:
      * The first 256 ids are always the raw bytes 0..255, in order. That
        means decode() never fails and ``encode(text)`` then ``decode()``
        round-trips arbitrary Unicode, including emoji and unseen scripts.
      * Learned ids start at 256.

    The merges are a list of (left, right) pairs applied in rank order, which
    is exactly how GPT-2/Qwen-style BPE works. Training is a simple
    most-frequent-pair loop -- slow on huge corpora, but this is meant to be
    run on a few tens of MB of text and the result is saved in the checkpoint.
    """

    def __init__(self, merges=None, vocab=None, pre_split=True):
        # merges: ordered list of [left, right] pairs, lowest rank first.
        self.merges = [tuple(m) for m in (merges or [])]
        # vocab: id -> list of byte values (0..255). Rebuilt if not given.
        if vocab is None:
            vocab = [list([b]) for b in range(256)]
        self.vocab = [list(v) for v in vocab]
        # pre_split: merge only within whitespace-delimited words, never
        # across a space. This is what keeps training cheap on large corpora.
        self.pre_split = pre_split
        self.vocab_size = len(self.vocab)
        self._rebuild_caches()

    def _rebuild_caches(self):
        # pair -> (new_id, rank). Lower rank == applied first.
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        # bytes-of-token -> id, used by encode().
        self.token_to_id = {tuple(v): i for i, v in enumerate(self.vocab)}

    # ---------------------------------------------------------- training
    @staticmethod
    def _to_chunks(text, pre_split):
        """Text -> list of independent id sequences.

        With pre_split on, each chunk is one word with the single whitespace
        character that *precedes* it attached (" a" rather than "a "), and any
        further whitespace character in a run becomes its own chunk. That is the
        behaviour of the original character loop, verified against it directly:
        ``'a  b'`` is ``[[97], [32], [32, 98]]`` and ``'  '`` is
        ``[[32], [32]]``. Keeping it byte-identical matters because the learned
        merges are saved in the checkpoint and must not shift.

        Note the attachment direction: the *last* character of a whitespace run
        leads the following word. 'a\\nb' therefore becomes [['a'], ['\\n', 'b']]
        -- the newline travels with 'b', not with 'a'. A whitespace run at the
        very end of the string has no word to lead, so each of its characters
        stands alone instead. Both facts matter to `split_text`, which may only
        cut immediately *before* a whitespace run: cutting after one would turn
        leading whitespace into trailing whitespace and change the tokenization.

        The regex does the same job 5x faster than a per-character Python loop
        (0.05s vs 0.27s on 3 MB). The test suite checks the two against each
        other on adversarial whitespace, including unicode separators.
        """
        if pre_split:
            return [list(piece.encode("utf-8")) for piece in _word_chunks(text)]
        return [list(text.encode("utf-8")) if text else []]

    @classmethod
    def from_text(cls, text, vocab_size=32768, min_frequency=2, verbose=False,
                  pre_split=True, workers=1):
        """Learn merges from `text` until the vocabulary reaches vocab_size.

        Cost: work scales with the number of distinct chunk *types*, not raw
        corpus length, because identical words share one entry.

        `workers` splits the initial pair count across processes; the merge
        loop itself is serial. Results are identical for any worker count.
        """
        if vocab_size <= 256:
            raise ValueError("vocab_size must be > 256 (the raw byte range)")

        weighted = cls._count_chunk_types(text, pre_split)
        chunks = list(weighted)
        weights = [weighted[c] for c in chunks]

        merges, vocab = [], [list([b]) for b in range(256)]
        pair_counts = count_pairs_parallel(chunks, weights, workers)
        pair_to_chunks = {}  # pair -> set of chunk indices containing it
        for i, chunk in enumerate(chunks):
            for pair in zip(chunk, chunk[1:]):
                pair_to_chunks.setdefault(pair, set()).add(i)

        # Selecting the best pair with max() looks like the obvious hot spot,
        # and profiling shows it dominating -- but it is a C-level scan of a
        # dict holding at most ~10k pairs, which is cheaper than the Python
        # bookkeeping a heap needs (a priority queue took 2.6s where this takes
        # 2.1s on a 3 MB corpus). Correctness also depends on this exact
        # tie-break: highest count, then the largest pair tuple.
        while len(vocab) < vocab_size:
            if not pair_counts:
                break
            pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
            if pair_counts[pair] < min_frequency:
                break
            new_id = len(vocab)
            vocab.append(vocab[pair[0]] + vocab[pair[1]])
            merges.append(pair)

            # Only chunks that contain `pair` can change, and the index says
            # exactly which ones -- no scan over all chunk types.
            for i in list(pair_to_chunks.get(pair, ())):
                old = chunks[i]
                new, _ = cls._merge_and_count(old, pair, new_id)
                if new == old:
                    continue
                weight = weights[i]
                for p in zip(old, old[1:]):
                    pair_counts[p] = pair_counts.get(p, 0) - weight
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    bucket = pair_to_chunks.get(p)
                    if bucket is not None:
                        bucket.discard(i)
                        if not bucket:
                            del pair_to_chunks[p]
                for p in zip(new, new[1:]):
                    pair_counts[p] = pair_counts.get(p, 0) + weight
                    pair_to_chunks.setdefault(p, set()).add(i)
                chunks[i] = new
            pair_counts.pop(pair, None)
            pair_to_chunks.pop(pair, None)
            if verbose and len(vocab) % 2048 == 0:
                print(f"  BPE {len(vocab):,}/{vocab_size:,} vocab", flush=True)
        return cls(merges=merges, vocab=vocab, pre_split=pre_split)

    @staticmethod
    def _count_chunk_types(text, pre_split):
        """Map each distinct chunk (as a tuple of byte ids) to its frequency.

        Identical words merge identically, so counting them once is a pure
        speed-up -- and it is what makes this tractable at all: the merge loop
        iterates over distinct types, never over the corpus.
        """
        weighted = {}
        for chunk in BPETokenizer._to_chunks(text, pre_split):
            if chunk:
                key = tuple(chunk)
                weighted[key] = weighted.get(key, 0) + 1
        return weighted

    @staticmethod
    def _merge_and_count(ids, pair, new_id):
        """Replace every `pair` with `new_id` and return the pair-count delta.

        Only the *neighbourhood* of each merged position can change: a pair
        like (a, b) is destroyed and at most two new pairs appear (left, new)
        and (new, right). Everything else keeps its count, so this never
        rescans the whole stream -- that is what makes vocab_size=32768
        tractable instead of quadratic in the corpus size.
        """
        merged = []
        changes = {}
        i, n = 0, len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                prev = merged[-1] if merged else None
                nxt = ids[i + 2] if i + 2 < n else None
                if prev is not None:
                    changes[(prev, pair[0])] = changes.get((prev, pair[0]), 0) - 1
                    changes[(prev, new_id)] = changes.get((prev, new_id), 0) + 1
                if nxt is not None:
                    changes[(pair[1], nxt)] = changes.get((pair[1], nxt), 0) - 1
                    changes[(new_id, nxt)] = changes.get((new_id, nxt), 0) + 1
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged, changes

    @staticmethod
    def _merge_ids(ids, pair, new_id):
        merged, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    # ------------------------------------------------------------ coding
    def encode_into(self, text, out):
        """Append the ids of `text` to the list `out`, avoiding a temp list.

        Same result as `out.extend(self.encode(text))`, but the per-chunk list
        is never built or returned, which is what makes encoding a multi-GB
        corpus bearable: one `out` list instead of one list per chunk.
        """
        for chunk in self._to_chunks(text, self.pre_split):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text):
        """Text -> ids, applying learned merges cheapest-rank-first.

        Chunking matches training exactly (see _to_chunks), so a word is
        tokenised the same way it was learned. Encoding is O(chunk length)
        per merge rather than recomputing a priority queue.
        """
        out = []
        self.encode_into(text, out)
        return out

    def _encode_chunk(self, data):
        ids = list(data)
        while len(ids) >= 2:
            # Find the pair present in the stream with the lowest merge rank.
            best_rank, best_pair = None, None
            for pair in zip(ids, ids[1:]):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break  # no applicable merge remains
            ids = self._merge_ids(ids, best_pair, 256 + best_rank)
        return ids

    def decode(self, ids):
        """ids -> text. Never raises: unknown ids are skipped."""
        data = bytearray()
        for i in ids:
            token = self.vocab[int(i)] if 0 <= int(i) < self.vocab_size else None
            if token is None:
                continue
            data.extend(token)
        # errors="replace" keeps a truncated multi-byte sequence printable
        # instead of raising mid-stream during generation.
        return data.decode("utf-8", errors="replace")

    def unknown_chars(self, text):
        """Byte-level BPE can encode anything, so this is always empty.

        Kept so callers do not have to special-case the tokenizer type.
        """
        return []

    # ---------------------------------------------------------- persistence
    def to_dict(self):
        return {"type": "bpe", "merges": [list(m) for m in self.merges],
                "vocab": self.vocab, "pre_split": self.pre_split}

    @classmethod
    def from_dict(cls, data):
        return cls(merges=data.get("merges"), vocab=data.get("vocab"),
                   pre_split=data.get("pre_split", True))


# ----------------------------------------------------------------------------
class TiktokenBPETokenizer:
    """The same vocabulary as a `BPETokenizer`, encoded by tiktoken's Rust core.

    This is a *speed* wrapper, not a different tokenizer: given the same merges
    it produces byte-identical ids to the Python `BPETokenizer`, so a checkpoint
    written by one can be read and encoded by the other. It exists because
    encoding is the bottleneck on large corpora -- pure-Python `encode` manages
    ~1.8 MB/s, while tiktoken reaches ~30 MB/s on the same vocabulary (measured
    on a 4.5 MB corpus), which turns a 40 GB corpus from ~6 hours into ~22
    minutes.

    Why this is safe to use interchangeably:
      * Our id layout already satisfies tiktoken's requirement that token id
        equals rank, with no gaps: ids 0..255 are the raw bytes and every
        learned merge continues at 256 in merge order. `mergeable_ranks` is
        therefore built directly from `vocab`.
      * tiktoken splits text with a regex before merging, so `pat_str` must
        reproduce our chunking rule exactly. `PAT_STR` does: one optional
        leading whitespace character attached to a run of non-whitespace, with
        each leftover separator as its own piece. That is precisely what
        `_word_chunks` produces, including the trailing-whitespace case (a
        final whitespace character matches the standalone alternative).
      * The test suite asserts id equality against `BPETokenizer` on
        adversarial input, which is the invariant that makes the two
        interchangeable.

    tiktoken is an optional dependency: importing this module does not require
    it, and `available()` reports whether it is installed.
    """

    # Must match _word_chunks. The first alternative attaches the single
    # whitespace character that leads a word to that word; the second covers any
    # remaining separator on its own, which is how extra whitespace inside a run
    # and a run at end-of-string are both handled.
    PAT_STR = r"\s?\S+|\s"

    def __init__(self, base, encoding=None):
        if encoding is None:
            encoding = self._build_encoding(base)
        self.base = base
        self._encoding = encoding
        # Expose the same attributes as BPETokenizer so callers -- including
        # the trainer, the checkpoint writer and ChatTokenWrapper -- do not
        # need to know which implementation they hold.
        self.merges = base.merges
        self.vocab = base.vocab
        self.pre_split = base.pre_split
        self.vocab_size = base.vocab_size

    # ------------------------------------------------------------- building
    @staticmethod
    def _build_encoding(base):
        """Create a tiktoken Encoding from a BPETokenizer's vocabulary."""
        tiktoken = _import_tiktoken()
        # vocab is id -> byte values, and id already equals rank, so this maps
        # each token's bytes to its rank. Later duplicates would overwrite
        # earlier ones, but a trained vocabulary has no duplicate byte strings.
        mergeable_ranks = {bytes(values): i for i, values in enumerate(base.vocab)}
        return tiktoken.Encoding(
            name="lm_weaver",
            pat_str=TiktokenBPETokenizer.PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )

    @classmethod
    def from_text(cls, text, vocab_size=32768, **kwargs):
        """Learn a vocabulary with BPETokenizer, then wrap it for fast encoding.

        Training itself stays in Python: it runs once and its cost is dwarfed by
        encoding a large corpus many times over.
        """
        return cls(BPETokenizer.from_text(text, vocab_size=vocab_size, **kwargs))

    @staticmethod
    def available():
        """True if tiktoken can be imported."""
        try:
            _import_tiktoken()
        except ImportError:
            return False
        return True

    # ------------------------------------------------------------- encoding
    def encode(self, text):
        return self._encoding.encode(text, allowed_special=set())

    def encode_into(self, text, out):
        """Append ids to `out`. Same result as encode(), no temp list."""
        out.extend(self._encoding.encode(text, allowed_special=set()))
        return out

    def encode_many(self, texts, num_threads=None):
        """Encode a list of strings in one call; ids are identical to encode().

        This is the fast path for a multi-GB corpus. tiktoken's `encode_batch`
        releases the GIL and splits the work across threads internally, while
        `encode` is strictly single-threaded per call. Measured on one machine
        (1.5 MB, 100k-char strings): encode 53 MB/s, encode_batch 96 MB/s.

        `num_threads` matters more than it looks: tiktoken defaults to 8
        threads *per call*, independent of the core count, so on a wide EPYC
        that silently caps throughput. Measured on a 10-core box: 1 thread
        34 MB/s, 2 -> 62, 4 -> 96, 8 -> 91, 10 -> 94. Four is the knee here.
        When running a process pool, set this to cores/workers so the two
        layers of parallelism do not fight each other.

        Falls back to per-string encode when tiktoken is too old to have
        `encode_batch`, so the ids never depend on the tiktoken version.
        """
        if not texts:
            return []
        batch = getattr(self._encoding, "encode_batch", None)
        if batch is None:  # pragma: no cover - very old tiktoken
            return [self.encode(t) for t in texts]
        if num_threads is None:
            return batch(list(texts), allowed_special=set())
        return batch(list(texts), num_threads=num_threads, allowed_special=set())

    def decode(self, ids):
        return self._encoding.decode([int(i) for i in ids])

    def unknown_chars(self, text):
        """Byte-level BPE can encode anything, so this is always empty."""
        return []

    # ---------------------------------------------------------- persistence
    def to_dict(self):
        """Serialise as a plain BPE checkpoint.

        The vocabulary is what defines the model, so the wrapper deliberately
        writes the underlying "bpe" payload: any lm_weaver build can then read
        the checkpoint and encode with the pure-Python path, with no tiktoken
        installed and no difference in ids. Only encoding speed depends on
        tiktoken, never correctness, so there is nothing extra to store.
        """
        return self.base.to_dict()

    @classmethod
    def from_dict(cls, data):
        """Rebuild from a checkpoint, using tiktoken when it is installed."""
        base = BPETokenizer.from_dict(data)
        if not cls.available():
            return base  # graceful: the Python encoder produces the same ids
        return cls(base)


def _import_tiktoken():
    """Import tiktoken, with an actionable message if it is missing."""
    try:
        import tiktoken
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "The 'tiktoken' tokenizer needs the optional tiktoken package.\n"
            "Install it with:  pip install tiktoken\n"
            "Otherwise use --tokenizer bpe, which produces identical ids."
        ) from exc
    return tiktoken


class CharTokenizer:
    def __init__(self, chars):
        if not chars:
            raise ValueError("tokenizer needs at least one character")
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def encode(self, text):
        """Characters not in the vocabulary are skipped."""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        """Map ids back to text. Unknown ids are skipped rather than raising."""
        return "".join(self.itos[int(i)] for i in ids if int(i) in self.itos)

    def unknown_chars(self, text):
        """Characters in text that this tokenizer cannot represent."""
        return sorted({c for c in text if c not in self.stoi})


# ----------------------------------------------------------------------------
# Checkpoint I/O: one format, defined once.
# ----------------------------------------------------------------------------
CHECKPOINT_FORMAT = 3


def tokenizer_from_checkpoint(checkpoint):
    """Rebuild the right tokenizer for a checkpoint.

    Format 3 stores a "tokenizer" dict with an explicit type. Formats 1 and 2
    only ever had character tokenizers and stored "chars_mapping", so they
    still load exactly as before.
    """
    saved = checkpoint.get("tokenizer")
    if saved:
        kind = saved.get("type")
        if kind == "bpe":
            # A "bpe" payload is what TiktokenBPETokenizer writes too, because
            # the vocabulary fully defines the tokenization. Preferring the
            # tiktoken encoder here means any BPE checkpoint encodes ~17x faster
            # on a machine that has tiktoken installed, with identical ids.
            # When tiktoken is absent this returns a plain BPETokenizer, so
            # checkpoints stay portable.
            return TiktokenBPETokenizer.from_dict(saved)
        if kind == "char":
            return CharTokenizer(saved["chars"])
        if kind == "chat":
            # Imported here: finetune imports this module, so a top-level
            # import would be circular.
            from .finetune import ChatTokenWrapper

            return ChatTokenWrapper.from_dict(saved)
        if kind == "hub":
            # A vocabulary taken from a pre-tokenized corpus. The payload
            # carries tokenizer.json inline, so this loads offline.
            from .hf_data import HubTokenizer

            return HubTokenizer.from_dict(saved)
        raise SystemExit(f"ERROR: unknown tokenizer type {kind!r} in checkpoint")
    # Legacy checkpoints: character vocabulary only.
    if "chars_mapping" in checkpoint:
        return CharTokenizer(checkpoint["chars_mapping"])
    raise SystemExit("ERROR: checkpoint has no tokenizer information")


@dataclass(frozen=True)
class AppConfig:
    """Training and generation settings. Independent of the network shape."""

    # optimisation
    lr: float = 1e-3
    min_lr: float = 1e-4  # cosine decay floor
    warmup_steps: int = 100
    grad_clip: float = 1.0
    batch_size: int = 32
    weight_decay: float = 0.01
    # data
    # Each token is seen `data_repeats` times per epoch. Shuffling happens at
    # read time, so repeating costs no memory -- unlike the old behaviour of
    # concatenating `shuffle_repeats` reshuffled copies of the whole corpus.
    data_repeats: int = 1
    val_fraction: float = 0.1
    seed: int = 1337
    # generation
    temperature: float = 0.8  # 0 = greedy
    top_k: int = 0  # 0 = disabled
    max_new_tokens: int = 250

    def to_dict(self):
        return asdict(self)

    def replace(self, **changes):
        """Return a copy with some fields changed."""
        return replace(self, **changes)

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def save_checkpoint(path, model, tokenizer, app_config, extra=None):
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "app_config": app_config.to_dict(),
    }
    # ChatTokenWrapper and BPETokenizer each know how to serialise themselves;
    # CharTokenizer predates that, so it keeps its own shape.
    if hasattr(tokenizer, "to_dict"):
        checkpoint["tokenizer"] = tokenizer.to_dict()
    else:
        checkpoint["tokenizer"] = {"type": "char", "chars": tokenizer.chars}
        # Also keep the old key so a pre-BPE loader can still read this file.
        checkpoint["chars_mapping"] = tokenizer.chars
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)


def load_checkpoint(path, map_location="cpu"):
    """Load a checkpoint dict saved by save_checkpoint()."""
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # weights_only was added in torch 2.0; older versions reject it.
        checkpoint = torch.load(path, map_location=map_location)
    return checkpoint

