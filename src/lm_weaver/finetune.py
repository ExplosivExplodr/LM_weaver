"""Fine-tuning a pretrained base model into a chat (or reasoning) model.

The pipeline this completes:

    1. train a base model      python3 -m lm_weaver train --preset base ...
    2. fine-tune it into chat  python3 -m lm_weaver finetune base.pth ...
    3. chat with the result    python3 -m lm_weaver chat chat.pth

Why a separate step rather than one training run: the base model should see as
much text as possible with no structure imposed on it ("maximum knowledge, no
more than an advanced autocomplete"). Chat behaviour is a thin layer on top --
turn boundaries, who speaks, and when to stop -- and teaching it last means it
is not washed out by millions of following tokens of raw text.

Two details matter and are easy to get wrong:

  * The vocabulary must grow to include the chat markers. They are appended
    *after* the pretrained ids, so every existing id keeps its meaning and the
    base model's embedding rows stay valid. New rows are initialised small and
    random, which is why fine-tuning needs at least a few hundred steps: the
    model has to learn the new tokens before it can use them.

  * The tokenizer used for fine-tuning is rebuilt on the fine-tuning data. A
    base model trained on, say, Wikipedia has a vocabulary that may not encode
    chat text efficiently; rebuilding keeps the merge list matched to the data
    the chat model actually sees. `--keep-vocab` skips this when you would
    rather preserve the base vocabulary exactly.
"""
import math
import os
import time

import torch

from .chat_format import (
    CONVERSATION_END,
    SPECIAL_TOKENS,
    USER_MARKER,
)
from .model import (
    AppConfig,
    BPETokenizer,
    ModelConfig,
    ScratchLanguageModel,
    load_checkpoint,
    save_checkpoint,
    tokenizer_from_checkpoint,
)

# Ids reserved for chat markers are added on top of whatever the base tokenizer
# had, so `base_vocab` is recorded and every marker id is base_vocab + index.
CHAT_FORMAT_VERSION = 1


def marker_ids(base_vocab):
    """Map each chat marker to its token id, appended after the base vocab.

    Storing them by index rather than by searching the vocabulary keeps this
    working even if a base tokenizer happens to contain similar bytes.
    """
    return {token: base_vocab + i for i, token in enumerate(SPECIAL_TOKENS)}


class ChatTokenWrapper:
    """Encodes text so that chat markers become single, atomic ids.

    A plain BPETokenizer would split ``<|assistant|>`` into a dozen byte-level
    pieces: the model would then have to *learn to spell* the marker before it
    could use it, and would happily generate half of one. This wrapper replaces
    each marker with its reserved id before encoding, and puts the text back
    when decoding.

    The wrapped tokenizer keeps its own ids unchanged, so `inner` is still
    exactly the base vocabulary -- only the ids above it are new.
    """

    def __init__(self, inner, base_vocab=None, reasoning=False):
        self.inner = inner
        self.base_vocab = inner.vocab_size if base_vocab is None else base_vocab
        self.ids = marker_ids(self.base_vocab)
        self.reverse = {i: token for token, i in self.ids.items()}
        # Longest first so no marker is matched inside a longer one.
        self._markers = sorted(self.ids, key=len, reverse=True)
        self.vocab_size = self.base_vocab + len(self._markers)
        # True for a model trained with --reasoning: prompts then open a think
        # block, because that is the state the model was trained to continue.
        self.reasoning = reasoning

    # ------------------------------------------------------------- encoding
    def _marker_positions(self, text):
        """Yield (start, end, token) for markers, in text order."""
        position = 0
        while position < len(text):
            best = None
            for token in self._markers:
                found = text.find(token, position)
                if found != -1 and (best is None or found < best[0]):
                    best = (found, token)
            if best is None:
                return
            start, token = best
            yield start, start + len(token), token
            position = start + len(token)

    def encode(self, text, out=None):
        """Ids for `text`, with each chat marker as one id.

        Returns a list, or appends to `out` when one is given (the same
        convention as BPETokenizer.encode_into).
        """
        result = [] if out is None else out
        pending = 0
        for start, end, token in self._marker_positions(text):
            if start > pending:
                self.inner.encode_into(text[pending:start], result)
            result.append(self.ids[token])
            pending = end
        if pending < len(text):
            self.inner.encode_into(text[pending:], result)
        return result

    def encode_into(self, text, out):
        self.encode(text, out=out)

    # ------------------------------------------------------------- decoding
    def decode(self, ids):
        """Text for `ids`, expanding chat marker ids back to their spelling."""
        pieces = []
        run = []
        for raw in ids:
            value = int(raw)
            token = self.reverse.get(value)
            if token is None:
                run.append(value)
                continue
            if run:
                pieces.append(self.inner.decode(run))
                run = []
            pieces.append(token)
        if run:
            pieces.append(self.inner.decode(run))
        return "".join(pieces)

    # ------------------------------------------------------------ utilities
    def unknown_chars(self, text):
        # A byte-level BPE can represent anything; markers are handled above.
        if hasattr(self.inner, "unknown_chars"):
            return self.inner.unknown_chars(text)
        return []

    def special_token_ids(self):
        return dict(self.ids)

    def stop_ids(self):
        """Ids that end an assistant turn.

        Generation stops on any of these. CONVERSATION_END ends the document;
        USER_MARKER means the model started narrating the next turn, which is
        the exact failure the old ``User:``/``Bot:`` format had.

        Nothing else may appear here. In particular THINK_START is *not* a stop
        id for a reasoning model: its prompt ends with that exact id, so the
        check would fire before the first token and the model would say nothing.
        THINK_END is not a stop id either -- the answer follows it, so stopping
        there would return a trace and no answer. The reasoning model's reply is
        therefore "trace<|/think|><|assistant|>answer", ended by the usual
        document marker, and `split_trace` separates the two halves for display.
        """
        return (self.ids[CONVERSATION_END], self.ids[USER_MARKER])

    def to_dict(self):
        """Serialise for a checkpoint: base vocab plus which tokeniser it wraps."""
        inner = self.inner
        if isinstance(inner, BPETokenizer):
            return {"type": "chat", "format": CHAT_FORMAT_VERSION,
                    "base_vocab": self.base_vocab, "reasoning": self.reasoning,
                    "inner": inner.to_dict()}
        return {"type": "chat", "format": CHAT_FORMAT_VERSION,
                "base_vocab": self.base_vocab, "reasoning": self.reasoning,
                "inner": {"type": "char", "chars": inner.chars}}

    @classmethod
    def from_dict(cls, data):
        inner_data = data.get("inner") or {}
        if inner_data.get("type") == "char":
            from .model import CharTokenizer
            inner = CharTokenizer(inner_data["chars"])
        else:
            inner = BPETokenizer.from_dict(inner_data)
        return cls(inner, base_vocab=data.get("base_vocab"),
                   reasoning=bool(data.get("reasoning")))


# ---------------------------------------------------------------------------
# Growing a base model to include the chat markers.
# ---------------------------------------------------------------------------
def expand_model(model, base_config, new_vocab_size):
    """Return a copy of `model` with a larger token embedding.

    Everything except the vocabulary-sized tensors is copied unchanged, so the
    base model's knowledge survives. Only two tensors depend on vocab_size:
    `token_embedding_table` and (when embeddings are not tied) `lm_head`.

    The new rows start as small random noise rather than zeros. Two tokens with
    identical embeddings are indistinguishable to the model and tend to stay
    that way, which shows up as the model never emitting the marker it needs in
    order to stop.
    """
    old_vocab = base_config.vocab_size
    if new_vocab_size <= old_vocab:
        raise ValueError(
            f"new vocab ({new_vocab_size}) must exceed the base vocab ({old_vocab})"
        )
    config = base_config.replace(vocab_size=new_vocab_size)
    grown = ScratchLanguageModel(config)

    # Copy every parameter that does not change shape. strict=False because the
    # two vocabulary tensors differ; copying the rest explicitly avoids relying
    # on load_state_dict to ignore shape mismatches.
    grown_state = grown.state_dict()
    for name, value in model.state_dict().items():
        if name in grown_state and grown_state[name].shape == value.shape:
            grown_state[name] = value.detach().clone()
    grown.load_state_dict(grown_state)

    with torch.no_grad():
        embed = grown.token_embedding_table.weight
        embed[:old_vocab] = model.token_embedding_table.weight.detach()
        torch.nn.init.normal_(embed[old_vocab:], mean=0.0, std=0.02)
        if not config.tie_embeddings:
            head = grown.lm_head.weight
            head[:old_vocab] = model.lm_head.weight.detach()
            torch.nn.init.normal_(head[old_vocab:], mean=0.0, std=0.02)
        # A tied head shares the embedding, so the rows above are already new.
    return grown


def load_base(path, device="cpu"):
    """Load a checkpoint's model, config and tokenizer without a chat wrapper."""
    checkpoint = load_checkpoint(path, map_location="cpu")
    config = ModelConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_checkpoint(checkpoint)
    model = ScratchLanguageModel(config)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as error:
        raise SystemExit(
            f"ERROR: weights in '{path}' do not match its config.\n{error}"
        )
    model.to(device)
    return model, config, tokenizer, checkpoint


# ---------------------------------------------------------------------------
# Turning conversation data into templated training text.
# ---------------------------------------------------------------------------
def conversation_text(turns, reasoning=None, base=False):
    """Render one conversation for training or for the base-model format."""
    from .chat_format import render_base_text, render_conversation

    if base:
        return render_base_text(turns)
    return render_conversation(turns, reasoning=reasoning)


def build_corpus(examples, reasoning_map=None, separator="\n\n"):
    """Join rendered conversations into one training string.

    `examples` is an iterable of turn lists. `reasoning_map` is parallel to it:
    either a list of per-example dicts (turn index -> trace), as produced by
    `apply_reasoning`, or a single dict keyed by example index. Returning one
    string keeps this compatible with the existing tokenizer/caching path,
    which is what makes fine-tuning reuse the memory fixes already in place.
    """
    per_example = isinstance(reasoning_map, dict)
    texts = []
    for index, turns in enumerate(examples):
        if reasoning_map is None:
            reasoning = None
        elif per_example:
            reasoning = reasoning_map.get(index)
        else:
            reasoning = reasoning_map[index]
        texts.append(conversation_text(turns, reasoning=reasoning))
    return separator.join(texts)


def extract_reasoning(turns):
    """Split reasoning traces out of assistant turns.

    Returns ``(clean_turns, reasoning_by_index, found)``. `found` is False when
    no turn contained a trace, which is how the trainer decides whether
    `--reasoning` is actually applicable to the data it was given.
    """
    from .chat_format import split_reasoning

    clean, reasoning, found = [], {}, False
    for index, (role, content) in enumerate(turns):
        if role != "assistant":
            clean.append((role, content))
            continue
        trace, answer = split_reasoning(content)
        if trace and answer:
            found = True
            reasoning[index] = trace
            clean.append((role, answer))
        else:
            # No trace, or a trace with no final answer: keep the text as-is so
            # no data is silently dropped.
            clean.append((role, content))
    return clean, reasoning, found


# ---------------------------------------------------------------------------
# The fine-tuning loop.
# ---------------------------------------------------------------------------
def lr_schedule(step, total_steps, peak_lr, min_lr, warmup):
    """Short warmup then cosine decay, as in pretraining but scaled down.

    Fine-tuning starts from a working model, so a long warmup is wasted steps;
    a few dozen is enough to let the newly added marker embeddings settle before
    the rest of the weights start moving.
    """
    warmup = max(1, min(warmup, total_steps))
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (peak_lr - min_lr)


def finetune(model, tokenizer, store, app_config, steps, batch_size,
             block_size, lr, min_lr, warmup, eval_every, eval_iters,
             val_fraction, temperature=None, top_k=None, max_new_tokens=None,
             device="cpu", seed=1337, log=print):
    """Train `model` on the token stream in `store`, in place; returns stats.

    The data handling is deliberately identical to pretraining: batches are
    random windows read out of the memory-mapped token file, so fine-tuning a
    large chat corpus costs no more memory than a small one.
    """
    n_tokens = store.length
    n_split = int((1.0 - val_fraction) * n_tokens)
    if n_tokens - n_split <= block_size:
        raise SystemExit(
            "ERROR: the fine-tuning corpus is too small to hold out a "
            f"validation split ({n_tokens:,} tokens). Add data or use a "
            "smaller --val-fraction."
        )

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=app_config.weight_decay
    )
    generator = torch.Generator().manual_seed(seed)

    def batch(offset, limit):
        x, y = store.batch(batch_size, block_size, generator,
                           offset=offset, limit=limit)
        return x.to(device), y.to(device)

    def get_batch(split):
        if split == "train":
            return batch(0, n_split)
        return batch(n_split, n_tokens - n_split)

    @torch.no_grad()
    def estimate_loss(iters):
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(iters)
            for i in range(iters):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                losses[i] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    model.train()
    stats = {"train": float("nan"), "val": float("nan")}
    best_val, best_step = float("inf"), 0
    started = time.time()
    for step in range(steps):
        current_lr = lr_schedule(step, steps, lr, min_lr, warmup)
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if app_config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), app_config.grad_clip)
        optimizer.step()

        if step % eval_every == 0 or step == steps - 1:
            stats = estimate_loss(eval_iters)
            if stats["val"] <= best_val:
                best_val, best_step = stats["val"], step
            log(
                f"STEP {step:5d} | LR {current_lr:.2e} | "
                f"TRAIN {stats['train']:.4f} | VAL {stats['val']:.4f} | "
                f"{time.time() - started:5.1f}s"
            )

    return {
        "train": stats["train"],
        "val": stats["val"],
        "best_val": best_val,
        "best_step": best_step,
        "seconds": time.time() - started,
        "train_tokens": n_split,
        "val_tokens": n_tokens - n_split,
    }


# ---------------------------------------------------------------------------
# Command line: `python3 -m lm_weaver finetune BASE.pth --data chat.jsonl`
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    from argparse import ArgumentParser

    parser = ArgumentParser(
        description="Fine-tune a base checkpoint into a chat or reasoning model."
    )
    parser.add_argument("base", help="base checkpoint produced by 'train'")
    parser.add_argument("--data", default=None,
                        help="plain-text chat corpus in this package's template; "
                             "if omitted, --hf-dataset / --jsonl is used")
    parser.add_argument("--jsonl", default=None,
                        help="conversation file (jsonl of message lists or rows)")
    hf = parser.add_argument_group("Hugging Face datasets")
    hf.add_argument("--hf-dataset", default=None, help="dataset name or local path")
    hf.add_argument("--hf-config", default=None)
    hf.add_argument("--hf-split", default="train")
    hf.add_argument("--hf-max-examples", type=int, default=None)
    parser.add_argument("--out", default="chat.pth", help="chat checkpoint to write")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=None,
                        help="default: keep the base model's block size")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="default 3e-4, lower than pretraining")
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                        default="auto")
    tok = parser.add_argument_group("vocabulary")
    tok.add_argument("--vocab-size", type=int, default=None,
                     help="learn a new BPE vocabulary of this size from the "
                          "fine-tuning data (default: keep the base vocab)")
    tok.add_argument("--keep-vocab", action="store_true",
                     help="reuse the base tokenizer exactly (default when "
                          "--vocab-size is not given)")
    fmt = parser.add_argument_group("format")
    fmt.add_argument("--reasoning", action="store_true",
                     help="train with <|think|> traces: reasoning is split out of "
                          "assistant turns and trained as a separate block")
    fmt.add_argument("--system-prompt", default=None,
                     help="prepend this system message to every conversation")
    gen = parser.add_argument_group("generation (saved in the checkpoint)")
    gen.add_argument("--temp", type=float, dest="temperature", default=0.7)
    gen.add_argument("--top-k", type=int, default=40)
    gen.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--token-cache", default=None)
    parser.add_argument("--tokenize-workers", type=int, default=0)
    return parser.parse_args(argv)


def load_examples(args):
    """Read conversation examples as [(role, text), ...] lists."""
    from .hf_data import example_to_turns

    examples = []
    if args.hf_dataset:
        from .hf_data import _import_datasets, _load_dataset

        datasets = _import_datasets()
        dataset = _load_dataset(
            datasets, args.hf_dataset, args.hf_config, args.hf_split, True
        )
        for row in dataset:
            turns = example_to_turns(row)
            if turns:
                examples.append(turns)
            if args.hf_max_examples and len(examples) >= args.hf_max_examples:
                break
        source = f"{args.hf_dataset} split={args.hf_split!r}"
    elif args.jsonl:
        import json

        with open(args.jsonl, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, list):
                    row = {"messages": row}
                turns = example_to_turns(row) if isinstance(row, dict) else None
                if turns:
                    examples.append(turns)
                if args.hf_max_examples and len(examples) >= args.hf_max_examples:
                    break
        source = args.jsonl
    else:
        raise SystemExit(
            "ERROR: no fine-tuning data. Pass --jsonl FILE, --hf-dataset NAME, "
            "or --data FILE."
        )

    if not examples:
        raise SystemExit(f"ERROR: no usable conversations in {source!r}.")

    # A system prompt applied to every conversation. Doing it here rather than
    # in the data keeps the rule in one place.
    if args.system_prompt:
        examples = [
            [("system", args.system_prompt)] + list(turns) for turns in examples
        ]
    return examples, source


def apply_reasoning(examples):
    """Split reasoning traces out, returning (examples, reasoning_maps, found)."""
    cleaned, maps, found_any = [], [], False
    for turns in examples:
        clean, reasoning, found = extract_reasoning(turns)
        cleaned.append(clean)
        maps.append(reasoning)
        found_any = found_any or found
    return cleaned, maps, found_any


def build_chat_tokenizer(base_tokenizer, text, args):
    """Wrap the base tokenizer so chat markers are single ids.

    With --vocab-size (and not --keep-vocab) a *new* BPE vocabulary is learned
    from the fine-tuning text first, which keeps the merge list matched to the
    data this model will actually see.
    """
    if args.vocab_size and not args.keep_vocab:
        if not isinstance(base_tokenizer, BPETokenizer):
            print(
                "NOTE: the base checkpoint uses a character tokenizer, so "
                "--vocab-size is ignored and its characters are kept."
            )
        else:
            print(f"LEARNING BPE VOCABULARY ({args.vocab_size:,}) FROM CHAT DATA...")
            started = time.time()
            inner = BPETokenizer.from_text(text, vocab_size=args.vocab_size)
            print(
                f"  learned {len(inner.merges):,} merges in "
                f"{time.time() - started:.1f}s"
            )
            return ChatTokenWrapper(inner)
    return ChatTokenWrapper(base_tokenizer)


def main(argv=None):
    args = parse_args(argv)

    device = args.device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    if not os.path.exists(args.base):
        raise SystemExit(f"ERROR: base checkpoint '{args.base}' not found.")

    torch.manual_seed(args.seed)
    print(f"STAGE 1: LOADING BASE MODEL FROM {args.base}...")
    base_model, base_config, base_tokenizer, base_checkpoint = load_base(args.base)
    print(
        f"  {base_model.num_parameters():,} parameters | "
        f"vocab={base_config.vocab_size} block_size={base_config.block_size} | "
        f"tokenizer={type(base_tokenizer).__name__}"
    )

    print("STAGE 2: READING CONVERSATION DATA...")
    examples, source = load_examples(args)
    reasoning_maps = None
    reasoning_found = False
    if args.reasoning:
        examples, reasoning_maps, reasoning_found = apply_reasoning(examples)
        if reasoning_found:
            print("  reasoning traces found and kept in <|think|> blocks")
        else:
            print(
                "  NOTE: --reasoning was given but no trace was found in the "
                "data.\n        Expected <|think|>...<|/think|>, <<reasoning>>, "
                "'Reasoning:' or a '####' separator.\n        Training as "
                "ordinary chat instead."
            )
    print(f"  {len(examples):,} conversations from {source}")

    text = build_corpus(examples, reasoning_maps)
    tokenizer = build_chat_tokenizer(base_tokenizer, text, args)
    new_vocab = tokenizer.vocab_size
    print(
        f"  CHAT TOKENIZER: vocab={new_vocab} "
        f"({len(SPECIAL_TOKENS)} markers on top of {tokenizer.base_vocab})"
    )

    print("STAGE 3: TOKENIZING (streamed to disk)...")
    token_path = args.token_cache or default_token_cache_path(args)
    store = _tokenize_to_disk(text, tokenizer, token_path, args)
    del text, examples

    # -------------------------------------------------------------- model
    block_size = args.block_size or base_config.block_size
    if new_vocab < base_config.vocab_size:
        raise SystemExit(
            f"ERROR: the fine-tuning tokenizer has {new_vocab} ids but the "
            f"base model expects {base_config.vocab_size}. Use --keep-vocab, "
            "or retrain the base model with this vocabulary."
        )
    if new_vocab > base_config.vocab_size:
        print(f"STAGE 4: GROWING VOCABULARY {base_config.vocab_size} -> {new_vocab}")
        model = expand_model(base_model, base_config, new_vocab)
    else:
        model = base_model
    model.config = model.config.replace(block_size=block_size)

    app_config = AppConfig.from_dict(base_checkpoint.get("app_config", {}))
    app_config = app_config.replace(
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        val_fraction=args.val_fraction,
        seed=args.seed,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
    )

    print("STAGE 5: FINE-TUNING...")
    stats = finetune(
        model, tokenizer, store, app_config,
        steps=args.steps,
        batch_size=args.batch_size,
        block_size=block_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup=args.warmup,
        eval_every=args.eval_every,
        eval_iters=args.eval_iters,
        val_fraction=args.val_fraction,
        device=device,
        seed=args.seed,
    )

    if stats["best_step"] < args.steps - 1:
        print(
            f"\nWARNING: validation loss was lowest at step {stats['best_step']} "
            f"({stats['best_val']:.4f}) and rose afterwards -- the model is "
            "overfitting the chat data.\nTry fewer --steps, more data, or a "
            "higher --val-fraction."
        )

    out_path = args.out
    if not os.path.splitext(out_path)[1]:
        out_path += ".pth"
    # Record the reasoning mode on the tokenizer itself: the loader needs it to
    # know whether to open a think block in the prompt.
    tokenizer.reasoning = bool(args.reasoning and reasoning_found)
    save_checkpoint(
        out_path,
        model,
        tokenizer,
        app_config,
        extra={
            "chat_format": CHAT_FORMAT_VERSION,
            "reasoning": bool(args.reasoning and reasoning_found),
            "base_checkpoint": args.base,
            "finetune_steps": args.steps,
            "finetune_source": source,
            "final_train_loss": stats["train"],
            "final_val_loss": stats["val"],
            "best_val_loss": stats["best_val"],
            "best_step": stats["best_step"],
            "steps": args.steps,
        },
    )
    print(
        f"\nFINE-TUNING COMPLETE: '{out_path}' "
        f"({os.path.getsize(out_path) / 1e6:.1f} MB) "
        f"in {stats['seconds']:.0f}s"
    )
    print(f"Chat with it:  python3 -m lm_weaver chat {out_path}")


def default_token_cache_path(args):
    """Cache file for this base + data + format combination."""
    import hashlib
    import tempfile

    key = f"{args.base}|{args.jsonl or args.hf_dataset}|{args.reasoning}|{args.vocab_size}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    cache_dir = os.path.join(tempfile.gettempdir(), "lm_weaver_tokens")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"chat-{digest}.bin")


def _tokenize_to_disk(text, tokenizer, token_path, args):
    """Tokenize `text` into `token_path`, reusing a valid cache if present.

    Same streaming path as pretraining: chunks are encoded (in parallel) and
    appended to a memory-mapped file, so memory does not grow with corpus size.
    """
    from .parallel_encode import encode_parallel, split_text
    from .token_store import TokenStore, write_tokens

    meta_path = token_path + ".meta"
    expected = str(len(text))
    if os.path.exists(token_path) and os.path.getsize(token_path) > 0:
        cached = None
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as handle:
                cached = handle.read().strip()
        if cached == expected:
            store = TokenStore.open(token_path)
            print(f"  REUSING TOKEN CACHE: {token_path} ({store.length:,} tokens)")
            return store

    started = time.time()
    chunks = split_text(text)
    encoded = encode_parallel(chunks, tokenizer, workers=args.tokenize_workers)
    total = write_tokens(token_path, encoded)
    elapsed = max(time.time() - started, 1e-9)
    with open(meta_path, "w", encoding="utf-8") as handle:
        handle.write(expected)
    if total == 0:
        raise SystemExit("ERROR: tokenizer produced no tokens for this corpus.")
    print(f"  {total:,} tokens in {elapsed:.1f}s ({total / elapsed:,.0f} tok/s)")
    return TokenStore.open(token_path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nFine-tuning interrupted. Nothing was saved.")
        raise SystemExit(130)
    except ValueError as error:
        raise SystemExit(f"CONFIG ERROR: {error}")
