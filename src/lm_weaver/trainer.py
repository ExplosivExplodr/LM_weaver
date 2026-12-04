# The network itself lives in model.py, which loader.py also imports, so a
# model trained here always loads there. Everything tunable is a flag:
# previously the model was created withing trainer.py
#   python3 trainer.py                     # defaults, saves my_lm.pth
#   python3 trainer.py --preset big        # a named size preset
#   python3 trainer.py --n-layer 8 --steps 20000
#   python3 trainer.py --data my.txt --out a.pth --temp 0.7 --top-k 40
#   python3 trainer.py --list-presets
import os
import time
from argparse import ArgumentParser

import torch

from .model import (
    AppConfig,
    BPETokenizer,
    CharTokenizer,
    ModelConfig,
    ScratchLanguageModel,
    TiktokenBPETokenizer,
    load_checkpoint,
    save_checkpoint,
)

if torch.backends.mps.is_available():
    device = "mps"  # Apple Silicon Metal
elif torch.cuda.is_available():
    device = "cuda"  # NVIDIA GPU
else:
    device = "cpu"  # Fallback to cpu if accelerator missing
print(f"LM Trainer Active on Engine: [{device.upper()}]")


# ----------------------------------------------------------------------------
# Model size presets. Each one is just a ModelConfig with different numbers.
# Measured with this dataset's 44-character vocabulary (from --list-presets):
#   tiny    ~107k    fast smoke test
#   small   ~349k
#   base    ~811k    default; good balance for this dataset
#   big     ~4.8M    often overfits a small corpus -- watch VAL LOSS
# Run `python3 trainer.py --list-presets` to print the live numbers.
# ----------------------------------------------------------------------------
PRESETS = {
    "tiny": ModelConfig(n_embd=64, n_head=4, n_layer=2, block_size=32),
    "small": ModelConfig(n_embd=96, n_head=4, n_layer=3, block_size=64),
    "base": ModelConfig(n_embd=128, n_head=4, n_layer=4, block_size=64),
    "big": ModelConfig(n_embd=256, n_head=8, n_layer=6, block_size=128),
    # The modern architecture: RoPE + fused SDPA + SwiGLU + qk_norm, no biases.
    # ~25M params. This is the sane ceiling for a *character-level* model --
    # 135M only makes sense after switching to subword tokens.
    "modern": ModelConfig(
        n_embd=512, n_head=8, n_layer=8, block_size=512,
        dropout=0.0, bias=False, bias_head=False, bias_head_out=False,
        pos_emb="rope", fused_attention=True, mlp="swiglu", qk_norm=True,
    ),
}


def parse_args():
    parser = ArgumentParser(description="Train a small character-level LM.")
    parser.add_argument("--data", default=None,
                        help="training text file (default: train_data.txt)")
    hf = parser.add_argument_group("Hugging Face datasets")
    hf.add_argument("--hf-dataset", default=None,
                    help="dataset id, e.g. HuggingFaceTB/smoltalk "
                         "(or a local .jsonl file)")
    hf.add_argument("--hf-config", default=None,
                    help="dataset config/subset name, e.g. everyday-conversations")
    hf.add_argument("--hf-split", default="train", help="split to use")
    hf.add_argument("--hf-max-examples", type=int, default=None,
                    help="stop after this many conversations")
    hf.add_argument("--text-field", default=None,
                    help="column holding raw document text, for pretraining "
                         "corpora like FineWeb-Edu (default: auto-detect "
                         "text/content/document)")
    hf.add_argument("--pretrain", action="store_true",
                    help="treat --hf-dataset as plain documents, not dialogue")
    hf.add_argument("--min-chars", type=int, default=0,
                    help="skip documents shorter than this many characters")

    tokd = parser.add_argument_group(
        "pre-tokenized datasets (skips tokenization entirely)"
    )
    tokd.add_argument("--tokenized-dataset", default=None,
                      help="dataset of token ids, e.g. anisoleai/fineweb-tokenized. "
                           "The ids are read straight from parquet, so no encoding "
                           "happens: tokenizing costs zero CPU. The corpus brings "
                           "its own vocabulary, so --tokenizer/--vocab-size are "
                           "ignored (and --vocab-size errors if it disagrees).")
    tokd.add_argument("--tokenized-column", default="token_ids",
                      help="column holding the token ids (default: token_ids)")
    tokd.add_argument("--tokenized-max-tokens", type=int, default=None,
                      help="stop after this many tokens, e.g. 2000000000 for 2B. "
                           "THIS IS THE ONLY THING BOUNDING THE DOWNLOAD: the "
                           "full corpus is multiple TB, and shards are streamed "
                           "in order until the limit is reached.")
    tokd.add_argument("--tokenized-max-shards", type=int, default=None,
                      help="stop after this many parquet shards (each ~2B tokens)")
    tokd.add_argument("--tokenized-tokenizer", default=None,
                      help="hub repo holding tokenizer.json, if it is not the "
                           "same repo as the data (default: --tokenized-dataset)")
    tokd.add_argument("--tokenized-eos", type=int, default=None,
                      help="EOS id; the held-out val split starts after one of "
                           "these rather than mid-document (default: from the "
                           "tokenizer's special tokens)")
    parser.add_argument("--out", default="my_lm.pth", help="checkpoint to write")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="base")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--list-presets", action="store_true")

    arch = parser.add_argument_group("model size (override the preset)")
    arch.add_argument("--block-size", type=int)
    arch.add_argument("--n-embd", type=int)
    arch.add_argument("--n-head", type=int)
    arch.add_argument("--n-layer", type=int)
    arch.add_argument("--dropout", type=float)

    modern = parser.add_argument_group(
        "modern architecture (all off by default; old checkpoints keep working)"
    )
    modern.add_argument("--pos-emb", choices=["learned", "rope"],
                        help="'rope' drops the learned position table entirely")
    modern.add_argument("--rope-base", type=float, help="RoPE frequency base")
    modern.add_argument("--fused-attention", action="store_true",
                        help="one QKV matmul + scaled_dot_product_attention")
    modern.add_argument("--mlp", choices=["mlp", "swiglu"],
                        help="'swiglu' is the Llama-style gated MLP")
    modern.add_argument("--qk-norm", action="store_true",
                        help="RMSNorm q/k before attention; needs --fused-attention")

    tok = parser.add_argument_group("tokenizer")
    tok.add_argument("--tokenizer", choices=["char", "bpe", "tiktoken"], default="char",
                     help="'bpe' learns a subword vocabulary (default: char); "
                          "'tiktoken' is the same vocabulary encoded by tiktoken, "
                          "~17x faster on large corpora (needs pip install tiktoken)")
    tok.add_argument("--vocab-size", type=int, default=None,
                     help="BPE vocabulary size (default 32768, Qwen-scale). "
                          "Must be left unset with --tokenized-dataset, which "
                          "takes its vocabulary from the corpus.")
    tok.add_argument("--vocab-chars", type=int, default=50_000_000,
                     help="characters sampled from the corpus to LEARN the "
                          "vocabulary (default 50M). The full corpus is always "
                          "tokenized; this only bounds the training sample, so "
                          "a 40 GB corpus never has to fit in RAM")

    train = parser.add_argument_group("training")
    train.add_argument("--lr", type=float)
    train.add_argument("--min-lr", type=float)
    train.add_argument("--warmup", type=int, help="warmup steps")
    train.add_argument("--batch-size", type=int)
    train.add_argument("--weight-decay", type=float)
    train.add_argument("--grad-clip", type=float)
    train.add_argument("--no-bias", action="store_true", help="disable bias terms")
    train.add_argument("--eval-every", type=int, default=250)
    train.add_argument("--eval-iters", type=int, default=20)
    train.add_argument("--skip-train-eval", action="store_true",
                       help="measure validation loss only. The train split costs "
                            "as much as val and is informational, so on long runs "
                            "this roughly halves eval overhead")

    ckpt = parser.add_argument_group("checkpointing")
    ckpt.add_argument("--backup-every", type=int, default=0,
                      help="write a resumable backup every N steps (0 = off). "
                           "Backups are <out>.step<N>.pth; the newest two are "
                           "kept, so a crash mid-write cannot destroy both")
    ckpt.add_argument("--resume", default=None, metavar="PATH",
                      help="continue training from a checkpoint or backup, "
                           "restoring weights, optimizer state and the step "
                           "counter so the LR schedule picks up where it left "
                           "off. Keep --steps as the TOTAL budget, not the "
                           "remainder")
    ckpt.add_argument("--save-on-interrupt", action="store_true",
                      help="save a resumable checkpoint on Ctrl+C instead of "
                           "losing the run")
    train.add_argument("--shuffle-repeats", type=int,
                       help="DEPRECATED, expands the corpus in RAM: use "
                            "--data-repeats instead")
    train.add_argument("--data-repeats", type=int,
                       help="how many times each token is seen per epoch "
                            "(replaces --shuffle-repeats; no extra memory)")
    train.add_argument("--tokenize-workers", type=int,
                       help="processes used to tokenize (default: min(cores, 8)). "
                            "Total parallelism = workers x --tokenize-threads")
    train.add_argument("--tokenize-threads", type=int, default=None,
                       help="threads per tokenize worker for tiktoken's internal "
                            "batching (default: cores / workers). tiktoken caps "
                            "itself at 8 threads per call, which is usually "
                            "past the point of diminishing returns")
    train.add_argument("--token-cache", default=None,
                       help="reuse/keep the token file at this path")
    train.add_argument("--reuse-tokens", action="store_true",
                       help="reuse the cached token file even if the corpus "
                            "changed (fast, but verify your data)")
    train.add_argument("--val-fraction", type=float)

    gen = parser.add_argument_group("generation (saved in the checkpoint)")
    gen.add_argument("--temp", type=float, dest="temperature",
                     help="0 = greedy, 1 = raw sampling")
    gen.add_argument("--top-k", type=int, help="0 = disabled")
    gen.add_argument("--max-new-tokens", type=int)
    return parser.parse_args()


def build_configs(args):
    """Merge preset + explicit flags into (ModelConfig, AppConfig)."""
    arch_changes = {
        "block_size": args.block_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "dropout": args.dropout,
    }
    # --shuffle-repeats is the old RAM-hungry spelling; accept it so existing
    # commands keep working, but never expand the corpus in memory again.
    repeats = args.data_repeats
    if args.shuffle_repeats is not None:
        repeats = args.shuffle_repeats
        print(
            "NOTE: --shuffle-repeats is deprecated and no longer duplicates "
            "the corpus in RAM.\n      Using it as --data-repeats instead."
        )
    app_changes = {
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "data_repeats": repeats,
        "val_fraction": args.val_fraction,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
    }
    model_config = PRESETS[args.preset].replace(
        **{k: v for k, v in arch_changes.items() if v is not None}
    )
    if args.no_bias:
        model_config = model_config.replace(bias=False)
    # Modern switches. `True` is only applied when the user asked for it, and
    # `--pos-emb`/`--mlp` only when given, so presets keep their own defaults.
    modern_changes = {
        "pos_emb": args.pos_emb,
        "rope_base": args.rope_base,
        "mlp": args.mlp,
    }
    model_config = model_config.replace(
        **{k: v for k, v in modern_changes.items() if v is not None}
    )
    if args.fused_attention:
        model_config = model_config.replace(fused_attention=True)
    if args.qk_norm:
        model_config = model_config.replace(qk_norm=True)
    app_config = AppConfig().replace(
        **{k: v for k, v in app_changes.items() if v is not None}
    )
    return model_config, app_config

def read_training_text(args):
    """Get the raw training text from a file, a HF dataset, or a local .jsonl."""
    if args.hf_dataset:
        if os.path.exists(args.hf_dataset):
            from .hf_data import load_jsonl_corpus

            return load_jsonl_corpus(
                args.hf_dataset,
                max_examples=args.hf_max_examples,
                text_field=args.text_field,
                min_chars=args.min_chars,
                as_documents=args.pretrain,
            )
        from .hf_data import load_document_corpus, load_hf_corpus

        # Plain-text corpora (FineWeb-Edu and friends) have no conversation
        # columns. --pretrain forces the document path; --text-field names the
        # column explicitly. Otherwise the dataset's own features decide.
        want_documents = (
            args.pretrain or args.text_field is not None or _hf_is_documents(args)
        )
        if want_documents:
            return load_document_corpus(
                args.hf_dataset,
                config=args.hf_config,
                split=args.hf_split,
                max_examples=args.hf_max_examples,
                text_field=args.text_field,
                min_chars=args.min_chars,
            )

        return load_hf_corpus(
            args.hf_dataset,
            config=args.hf_config,
            split=args.hf_split,
            max_examples=args.hf_max_examples,
        )

    path = args.data or "train_data.txt"
    if not os.path.exists(path):
        raise SystemExit(
            f"\nCRITICAL ERROR: '{path}' was not found in this folder!\n"
            "Create a text file with your data (see readme.md), or train "
            "straight from a Hugging Face dataset with --hf-dataset flag such as:\n"
            "  python3 trainer.py --hf-dataset HuggingFaceTB/smoltalk "
            "--hf-config everyday-conversations"
        )
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _hf_is_documents(args):
    """True if the dataset's schema looks like plain text rather than dialogue.

    Reads only the declared features (no rows are downloaded for this check),
    so it works for a 1.3T-token corpus as cheaply as for a tiny one. Any
    failure is treated as "unknown -> not documents", which keeps the old
    conversation behaviour as the default.
    """
    try:
        from .hf_data import DOCUMENT_COLUMNS, MESSAGE_COLUMNS, PROMPT_COLUMNS

        datasets = _import_datasets()
        builder = datasets.load_dataset_builder(
            args.hf_dataset, name=args.hf_config
        )
        names = set(builder.info.features or {})
    except Exception:
        return False
    if names & (set(MESSAGE_COLUMNS) | set(PROMPT_COLUMNS)):
        return False
    return bool(names & set(DOCUMENT_COLUMNS))


def _import_datasets():
    from .hf_data import _import_datasets as importer

    return importer()


def describe_source(args):
    if args.tokenized_dataset:
        where = f"{args.tokenized_dataset} (tokenized, {args.tokenized_column})"
        budget = args.tokenized_max_tokens
        if budget:
            where += f" max_tokens={budget:,}"
        if args.tokenized_max_shards:
            where += f" max_shards={args.tokenized_max_shards}"
        return where
    if args.hf_dataset:
        where = args.hf_dataset
        if args.hf_config:
            where += f" [{args.hf_config}]"
        return f"{where} split={args.hf_split!r}"
    return args.data or "train_data.txt"


def iter_training_documents(args, announce=True):
    """Yield the corpus as a stream of documents.

    Used for Hugging Face corpora, where the whole dataset can be far larger
    than RAM. Reading a local file still returns one string (it is already on
    disk and the OS can page it), but a dataset is streamed row by row so a
    40 GB corpus never has to be materialised -- which is what OOM-killed the
    first FineWeb-Edu attempt at 180 GB RSS.

    Returns None when the source is a local file, so the caller knows it can
    use the simple in-memory path.
    """
    if not args.hf_dataset or os.path.exists(args.hf_dataset):
        return None

    from .hf_data import iter_document_corpus

    want_documents = (
        args.pretrain or args.text_field is not None or _hf_is_documents(args)
    )
    if not want_documents:
        # Conversations are small and few; the existing loader is fine and
        # returns completed chat template strings.
        return None

    if announce:
        print(
            f"STREAMING DOCUMENTS FROM {describe_source(args)} "
            "(the corpus is never held in RAM)"
        )
    return iter_document_corpus(
        args.hf_dataset,
        config=args.hf_config,
        split=args.hf_split,
        max_examples=args.hf_max_examples,
        text_field=args.text_field,
        min_chars=args.min_chars,
    )


def sample_vocabulary_text(documents, max_chars):
    """Concatenate documents until `max_chars`, for learning the vocabulary.

    Learning merges needs a representative *sample*, not the whole corpus: a
    few tens of MB already contains essentially every word that matters, and
    `BPETokenizer.from_text` cost scales with distinct chunk types rather than
    corpus length. Bounding the sample is what keeps vocabulary training cheap
    on a 40 GB run.

    Documents are joined with blank lines so the sample has the same shape as
    the corpus, including the whitespace the tokenizer will actually see.
    """
    parts, total = [], 0
    for document in documents:
        parts.append(document)
        total += len(document) + 2
        if total >= max_chars:
            break
    text = "\n\n".join(parts)
    print(
        f"VOCABULARY SAMPLE: {len(text):,} chars from {len(parts):,} documents "
        f"(limit {max_chars:,}; the full corpus is still tokenized)"
    )
    return text


def load_corpus(raw_text, block_size, source="the dataset"):
    """Validate the corpus and measure its natural length.

    This used to duplicate the whole text `shuffle_repeats` times in memory,
    which is what made a large corpus run out of RAM before training started.
    Shuffling no longer needs a copy of the text at all -- batches are drawn at
    random offsets from the token file -- so all that is left to do here is
    check the text is usable and report its size.
    """
    raw_text = raw_text.strip()
    if len(raw_text) <= block_size:
        raise SystemExit(
            f"\nCRITICAL ERROR: {source} is empty or too short.\n"
            f"It needs more than block_size={block_size} characters."
        )
    return len(raw_text)


def _default_token_path(args):
    """Where to cache the tokenized corpus for this run's data + tokenizer.

    The name includes a hash of the source description, tokenizer and vocab
    size so a stale cache is never silently reused for different data.
    """
    import hashlib
    import tempfile

    key = f"{describe_source(args)}|{args.tokenizer}|{vocab_size(args)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    cache_dir = os.path.join(tempfile.gettempdir(), "lm_weaver_tokens")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"tokens-{digest}.bin")


def _build_token_store(text, tokenizer, token_path, args, app_config,
                       documents=None):
    """Tokenize `text` into `token_path` (reusing it when valid), then open it.

    Pass either `text` (a whole corpus in memory) or `documents` (an iterable
    that streams the corpus). The streaming path is what makes a corpus larger
    than RAM workable: chunks are pulled from the iterator and handed straight
    to the encoder, so peak memory is a few chunks rather than the corpus.
    """
    from .parallel_encode import encode_parallel, iter_document_chunks, split_text
    from .token_store import TokenStore, write_tokens

    streaming = documents is not None
    meta_path = token_path + ".meta"
    # A streamed corpus has no known length up front, so the cache key is the
    # source description instead. That is enough to detect "different data" and
    # avoids buffering the corpus just to measure it.
    expected_meta = "stream:" + describe_source(args) if streaming else str(len(text))

    if os.path.exists(token_path) and os.path.getsize(token_path) > 0:
        cached = None
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as handle:
                cached = handle.read().strip()
        if args.reuse_tokens or cached == expected_meta:
            store = TokenStore.open(token_path)
            print(
                f"REUSING TOKEN CACHE: {token_path} "
                f"({store.length:,} tokens). Delete it to re-tokenize."
            )
            return store, store.length
        print(
            "TOKEN CACHE IS STALE (corpus or tokenizer changed), rebuilding..."
        )

    workers = args.tokenize_workers
    started = time.time()
    state = {"last": 0.0, "chars": 0}

    def show(total):
        # Print at most ~10 progress lines instead of one per chunk. With a
        # streamed corpus the character count is a running total, so progress
        # is reported in tokens and MB/s rather than as a percentage.
        now = time.time()
        if now - state["last"] < 5.0:
            return
        state["last"] = now
        elapsed = max(now - started, 1e-9)
        if streaming:
            chars = state["chars"]
            print(
                f"  tokenized {total:,} tokens from {chars / 1e6:.0f} MB "
                f"({chars / 1e6 / elapsed:.1f} MB/s) in {elapsed:.0f}s",
                flush=True,
            )
        else:
            pct = 100.0 * total / max(len(text), 1)
            print(
                f"  tokenized {total:,} tokens ({pct:5.1f}%) in "
                f"{elapsed:.0f}s",
                flush=True,
            )

    def counted(chunks):
        # Track how much text has gone through, for the streaming progress line.
        for chunk in chunks:
            state["chars"] += len(chunk)
            yield chunk

    if streaming:
        chunks = counted(iter_document_chunks(documents))
    else:
        chunks = split_text(text)
    encoded = encode_parallel(
        chunks, tokenizer, workers=workers,
        threads_per_worker=getattr(args, "tokenize_threads", None),
    )
    n_tokens = write_tokens(token_path, encoded, progress=show)
    elapsed = time.time() - started
    with open(meta_path, "w", encoding="utf-8") as handle:
        handle.write(expected_meta)

    if n_tokens == 0:
        raise SystemExit("ERROR: tokenizer produced no tokens for this corpus.")
    n_chars = state["chars"] if streaming else len(text)
    mb = n_chars / 1e6
    print(
        f"TOKENIZED {n_tokens:,} tokens in {elapsed:.1f}s "
        f"({mb / max(elapsed, 1e-9):.2f} MB/s, "
        f"{n_tokens / max(elapsed, 1e-9):,.0f} tok/s)"
    )
    return TokenStore.open(token_path), n_tokens


def _build_token_store_from_tokens(args, token_path):
    """Write a TokenStore from an already-tokenized dataset. No encoding.

    The counterpart of `_build_token_store` for --tokenized-dataset. There is
    no tokenizer in the loop at all: ids come out of parquet, are widened to
    int32 and appended to the same `.bin` the rest of the trainer reads, so
    everything downstream (TokenStore, TokenSlice, --reuse-tokens) is
    unchanged.

    A cache key includes the dataset, the token budget and the column, because
    reusing a 2B-token cache after asking for 8B tokens would silently train
    on a fifth of the data.
    """
    from .hf_data import iter_token_arrays
    from .token_store import TokenStore, write_token_arrays

    meta_path = token_path + ".meta"
    expected_meta = (
        f"tokenized:{args.tokenized_dataset}:{args.tokenized_column}:"
        f"{args.tokenized_max_tokens}:{args.tokenized_max_shards}"
    )

    if os.path.exists(token_path) and os.path.getsize(token_path) > 0:
        cached = None
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as handle:
                cached = handle.read().strip()
        if args.reuse_tokens or cached == expected_meta:
            store = TokenStore.open(token_path)
            print(
                f"REUSING TOKEN CACHE: {token_path} "
                f"({store.length:,} tokens). Delete it to re-read the dataset."
            )
            return store, store.length
        print(
            "TOKEN CACHE IS STALE (dataset, token budget or column changed), "
            "rebuilding..."
        )

    started = time.time()
    state = {"last": 0.0}

    def show(total):
        now = time.time()
        if now - state["last"] < 5.0:
            return
        state["last"] = now
        elapsed = max(now - started, 1e-9)
        print(
            f"  copied {total:,} tokens ({total / elapsed / 1e6:.1f}M tok/s) "
            f"in {elapsed:.0f}s",
            flush=True,
        )

    blocks = iter_token_arrays(
        args.tokenized_dataset,
        config=args.hf_config,
        split=args.hf_split,
        max_tokens=args.tokenized_max_tokens,
        max_shards=args.tokenized_max_shards,
        column=args.tokenized_column,
    )
    n_tokens = write_token_arrays(token_path, blocks, progress=show)
    elapsed = time.time() - started
    with open(meta_path, "w", encoding="utf-8") as handle:
        handle.write(expected_meta)

    if n_tokens == 0:
        raise SystemExit(
            "ERROR: the tokenized dataset produced no tokens. Check "
            "--tokenized-column and --hf-split."
        )
    size_mb = os.path.getsize(token_path) / 1e6
    print(
        f"WROTE {n_tokens:,} tokens to {token_path} ({size_mb:.0f} MB) in "
        f"{elapsed:.1f}s ({n_tokens / max(elapsed, 1e-9) / 1e6:.1f}M tok/s, "
        "no encoding)"
    )
    return TokenStore.open(token_path), n_tokens


class TokenSlice:
    """A memory-mapped view over part of a TokenStore (train or val).

    Slicing a memmap would copy; this just records an offset and a length, so
    splitting train/val costs 16 bytes of memory instead of two arrays.
    """

    def __init__(self, store, offset, length):
        self._store = store
        self._offset = offset
        self.length = length

    def batch(self, batch_size, block_size, generator):
        return self._store.batch(
            batch_size, block_size, generator, offset=self._offset,
            limit=self.length,
        )


def get_lr(step, app_config, total_steps):
    # Linear warmup then cosine decay -- the standard small-LM schedule.
    warmup = min(app_config.warmup_steps, total_steps)
    if warmup and step < warmup:
        return app_config.lr * (step + 1) / warmup
    if total_steps <= warmup:
        return app_config.lr
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)))
    return app_config.min_lr + cosine.item() * (app_config.lr - app_config.min_lr)


def checkpoint_state(model, optimizer, step, best_val, best_step, generator=None):
    """The training state that has to survive a restart.

    Model weights alone are not enough to resume: the optimizer's moment
    estimates carry the run's momentum, and the step counter drives the LR
    schedule. Restoring weights without the step would silently re-run warmup
    at full learning rate, which can undo a long run in a few hundred steps.

    Everything here is tensors, ints or floats so that `torch.load(...,
    weights_only=True)` still accepts the file -- a resume checkpoint is
    loaded by the same function as any other.
    """
    state = {
        "step": int(step),
        "best_val": float(best_val),
        "best_step": int(best_step),
        # Serialised as a tensor dict: _extra_state is unsupported under
        # weights_only and silently dropped, losing AdamW's moments.
        "optimizer_state": optimizer.state_dict(),
        # The GLOBAL RNG, not just the batch generator. Dropout masks are drawn
        # from it, so without this a resumed run silently continues with a
        # different dropout sequence even though weights, optimizer moments and
        # batch order are all restored exactly. It is also why a checkpoint
        # write must not disturb global RNG state (see save_checkpoint).
        "torch_rng_state": torch.get_rng_state(),
    }
    if generator is not None:
        # Preserves the sample order across the restart, so the resumed run
        # sees the same batches an uninterrupted one would.
        state["generator_state"] = generator.get_state()
    return state


def restore_optimizer(optimizer, saved_state):
    """Load AdamW state in place, tolerating an empty/degenerate dict."""
    if saved_state:
        optimizer.load_state_dict(saved_state)


def resume_step(state):
    """The step a resumed run should start at (0 when there is no state)."""
    if not state:
        return 0
    return int(state.get("step", 0)) + 1


def backup_path(out_path, step):
    """`run.pth` -> `run.step14.pth`, keeping the last N for safety."""
    root, ext = os.path.splitext(out_path)
    return f"{root}.step{step}{ext or '.pth'}"


def prune_backups(out_path, keep=2):
    """Delete all but the `keep` newest backups of `out_path`.

    Two are kept rather than one: if the machine dies *while* writing, the
    partially written file is the newest and would be useless on its own.
    """
    root, ext = os.path.splitext(out_path)
    ext = ext or ".pth"
    directory = os.path.dirname(out_path) or "."
    prefix = os.path.basename(root) + ".step"
    found = []
    try:
        for name in os.listdir(directory):
            if name.startswith(prefix) and name.endswith(ext):
                stem = name[len(prefix):-len(ext)]
                if stem.isdigit():
                    found.append((int(stem), os.path.join(directory, name)))
    except OSError:
        return []
    found.sort(reverse=True)
    removed = []
    for _, path in found[keep:]:
        try:
            os.remove(path)
            removed.append(path)
        except OSError:
            pass
    return removed


DEFAULT_VOCAB_SIZE = 32768


def vocab_size(args):
    """The BPE vocabulary size to learn, resolving the flag's None default.

    None means "not specified", which matters for --tokenized-dataset: there
    the vocabulary comes from the corpus, and only an explicit --vocab-size is
    treated as a request that can disagree with it.
    """
    return DEFAULT_VOCAB_SIZE if args.vocab_size is None else args.vocab_size


def build_tokenizer(text, kind="char", vocab_size=2048):
    """Build the tokenizer named by --tokenizer.

    "char" keeps the original one-id-per-character behaviour. "bpe" learns a
    byte-level vocabulary of `vocab_size` tokens, which is what makes larger
    models worth training: a 500-character sentence becomes ~120 tokens
    instead of 500, so the same block_size covers far more text.

    "tiktoken" learns exactly the same vocabulary as "bpe" but encodes it with
    tiktoken's Rust core, which is ~17x faster. The ids are identical, so the
    choice only affects speed; it matters when the corpus is large enough that
    encoding dominates the run.
    """
    if kind == "char":
        return CharTokenizer.from_text(text)
    if kind == "bpe":
        return BPETokenizer.from_text(text, vocab_size=vocab_size)
    if kind == "tiktoken":
        if not TiktokenBPETokenizer.available():
            raise SystemExit(
                "ERROR: --tokenizer tiktoken needs the optional tiktoken package.\n"
                "Install it with:  pip install tiktoken\n"
                "Or use --tokenizer bpe, which produces identical ids."
            )
        return TiktokenBPETokenizer.from_text(text, vocab_size=vocab_size)
    raise SystemExit(f"ERROR: unknown tokenizer {kind!r}")


def main():
    args = parse_args()

    if args.tokenized_dataset and args.hf_dataset:
        raise SystemExit(
            "ERROR: use either --tokenized-dataset or --hf-dataset, not both.\n"
            "--tokenized-dataset reads token ids from parquet and skips "
            "tokenizing; --hf-dataset reads text and tokenizes it."
        )

    if args.list_presets:
        from .model import count_parameters

        for name, preset in PRESETS.items():
            params = count_parameters(ScratchLanguageModel(preset))
            print(
                f"{name:6s} {params:>10,} params | n_embd={preset.n_embd} "
                f"n_head={preset.n_head} n_layer={preset.n_layer} "
                f"block_size={preset.block_size}"
            )
        return

    model_config, app_config = build_configs(args)
    torch.manual_seed(app_config.seed)

    if args.tokenized_dataset:
        store, n_tokens, model_config, tokenizer = _run_tokenized_dataset(
            args, model_config
        )
    else:
        store, n_tokens, model_config, tokenizer = _run_text_corpus(
            args, model_config, app_config
        )
    _train(args, model_config, app_config, store, n_tokens, tokenizer)


def _run_tokenized_dataset(args, model_config):
    """Open a pre-tokenized corpus and adopt the vocabulary that produced it.

    Returns (store, n_tokens, model_config, tokenizer) like `_run_text_corpus`,
    but with no tokenization step: the ids are already on disk, so this is a
    copy-and-widen, bounded by network and disk rather than CPU.
    """
    from .hf_data import HubTokenizer, load_tokenizer_from_dataset

    print(f"STAGE 1: READING PRE-TOKENIZED DATA FROM {describe_source(args)}...")
    repo = args.tokenized_tokenizer or args.tokenized_dataset
    raw_tokenizer = load_tokenizer_from_dataset(repo)
    tokenizer = HubTokenizer(raw_tokenizer, repo, eos_id=args.tokenized_eos)

    # The corpus fixes the vocabulary size. Allowing --vocab-size to change the
    # embedding would build a table the ids cannot address, so a mismatch is an
    # error rather than a silent override: an explicit --vocab-size means the
    # caller expected a tokenizer this is not.
    if (args.vocab_size is not None
            and args.vocab_size != tokenizer.vocab_size):
        raise SystemExit(
            f"ERROR: --vocab-size {args.vocab_size:,} does not match the "
            f"tokenizer behind {repo!r}, which has {tokenizer.vocab_size:,} "
            "tokens.\n"
            "A pre-tokenized corpus is only meaningful with the vocabulary "
            "that produced it -- the ids are indices into that BPE. Drop "
            "--vocab-size to accept the dataset's vocabulary, or point "
            "--tokenized-dataset at a corpus tokenized with your tokenizer."
        )

    model_config = model_config.replace(vocab_size=tokenizer.vocab_size)
    print(
        f"TOKENIZER: {type(tokenizer).__name__} from {repo} | "
        f"vocab={tokenizer.vocab_size:,} | eos={tokenizer.eos_id}"
    )
    if args.tokenizer != "char":
        print(
            f"NOTE: --tokenizer {args.tokenizer} is ignored; the ids come "
            "from the dataset's own vocabulary."
        )

    token_path = args.token_cache or _default_token_path(args)
    store, n_tokens = _build_token_store_from_tokens(args, token_path)

    budget = args.tokenized_max_tokens
    if budget is not None and n_tokens < budget:
        print(
            f"NOTE: asked for {budget:,} tokens but the dataset yielded "
            f"{n_tokens:,} (it ran out before the limit)."
        )
    return store, n_tokens, model_config, tokenizer


def _run_text_corpus(args, model_config, app_config):
    """Read text, learn a vocabulary from it, tokenize to disk, open the store.

    The original path, unchanged: works for a local file, a dialogue dataset or
    a streaming pretraining corpus.
    """
    print(f"STAGE 1: IMPORTING TRAINING DATA FROM {describe_source(args)}...")
    # Stream a large dataset instead of materialising it. `text` stays None on
    # that path, and the vocabulary is learned from a bounded sample.
    documents = iter_training_documents(args)
    if documents is not None:
        vocab_text = sample_vocabulary_text(documents, args.vocab_chars)
        n_chars = None  # unknown until the stream is drained
        print(
            "DATA CONFIGURED! STREAMING THE CORPUS -- total size is reported "
            "after tokenizing."
        )
        # A generator is single-use: the vocabulary sample consumed it, so the
        # corpus has to be re-opened for the tokenizing pass. This is a second
        # read of the dataset, not a copy of it in RAM.
        documents = iter_training_documents(args, announce=False)
    else:
        text = read_training_text(args)
        n_chars = load_corpus(
            text, model_config.block_size, source=describe_source(args)
        )
        vocab_text = text
        print(f"DATA CONFIGURED! TOTAL ANALYZED CHARS: {n_chars:,}")

    tokenizer = build_tokenizer(
        vocab_text, args.tokenizer, vocab_size(args)
    )
    model_config = model_config.replace(vocab_size=tokenizer.vocab_size)
    print(
        f"TOKENIZER: {type(tokenizer).__name__} | vocab={tokenizer.vocab_size:,}"
    )
    if documents is not None:
        del vocab_text  # only the sample is needed; the stream is re-read

    # -------------------------------------------------- tokenize to disk
    # The raw text is released as soon as its chunks have been handed to the
    # workers, so peak memory is a few chunks rather than the whole corpus.
    token_path = args.token_cache or _default_token_path(args)
    if documents is not None:
        store, n_tokens = _build_token_store(
            None, tokenizer, token_path, args, app_config, documents=documents
        )
        if n_chars is None:
            n_chars = 0  # reported from the tokenizer's own count below
    else:
        store, n_tokens = _build_token_store(
            text, tokenizer, token_path, args, app_config
        )
        del text  # the token file is the corpus from here on
    return store, n_tokens, model_config, tokenizer


def _write_resume(path, model, tokenizer, app_config, optimizer, step,
                  best_val, best_step, generator=None):
    """Save everything needed to continue this run, via save_checkpoint.

    Written through the same writer as a normal checkpoint so a backup is a
    valid model file too -- you can point loader.py at it, and `--resume`
    reads it with the standard loader.
    """
    # save_checkpoint perturbs the GLOBAL torch RNG (touching tensors/moving
    # them to MPS draws from it). Dropout reads that same RNG, so without this
    # guard simply *writing a backup* would change every later dropout mask and
    # make the run diverge from one that did not back up.
    rng_before = torch.get_rng_state()
    try:
        save_checkpoint(
            path,
            model,
            tokenizer,
            app_config,
            extra=checkpoint_state(
                model, optimizer, step, best_val, best_step, generator
            ),
        )
    finally:
        torch.set_rng_state(rng_before)


def _load_resume(path, model, model_config, optimizer):
    """Restore weights + optimizer state from a checkpoint/backup.

    Returns the saved state dict. The architecture must match: loading a
    differently shaped model would fail deep inside load_state_dict with a
    wall of tensor sizes, so check the shape up front and say what differs.
    """
    checkpoint = load_checkpoint(path, map_location=device)
    saved = ModelConfig.from_dict(checkpoint["config"])
    if saved != model_config:
        differing = [
            f"{field}: checkpoint={getattr(saved, field)!r} "
            f"this run={getattr(model_config, field)!r}"
            for field in ("n_layer", "n_embd", "n_head", "block_size", "vocab_size")
            if getattr(saved, field) != getattr(model_config, field)
        ]
        raise SystemExit(
            f"ERROR: {path!r} was built with a different architecture.\n  "
            + "\n  ".join(differing)
            + "\nResume with the same --preset / size flags as the original "
            "run (omit them to reuse the checkpoint's values)."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    restore_optimizer(optimizer, checkpoint.get("optimizer_state"))
    return checkpoint


def _train(args, model_config, app_config, store, n_tokens, tokenizer):
    """Build the model and run the training loop.

    Split out of `main()` so the two data paths (`_run_text_corpus` and
    `_run_tokenized_dataset`) both hand the same things -- a token store, its
    length, the final `ModelConfig` and the matching tokenizer -- to identical
    training code. Nothing below is aware of where the tokens came from.

    `tokenizer` is kept for the checkpoint: without it a saved model cannot
    decode what it predicts, and a corpus-specific vocabulary would be lost.
    """
    # Hold out the tail of the corpus: a loss the model never trained on.
    n_split = int((1.0 - app_config.val_fraction) * n_tokens)
    if n_tokens - n_split <= model_config.block_size:
        raise SystemExit(
            f"\nCRITICAL ERROR: not enough data to hold out "
            f"{app_config.val_fraction:.0%} for validation.\nAdd more training "
            "text or lower --val-fraction."
        )
    train_store = TokenSlice(store, 0, n_split)
    val_store = TokenSlice(store, n_split, n_tokens - n_split)
    print(
        f"TOKENS: {n_tokens:,} total | train {n_split:,} | "
        f"val {n_tokens - n_split:,}"
    )

    model = ScratchLanguageModel(model_config).to(device)
    print(
        f"MODEL: {model.num_parameters():,} parameters | "
        f"vocab={model_config.vocab_size} block_size={model_config.block_size} "
        f"n_layer={model_config.n_layer} n_embd={model_config.n_embd} "
        f"n_head={model_config.n_head}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=app_config.lr, weight_decay=app_config.weight_decay
    )

    # A single generator keeps the sample order reproducible from --seed.
    batch_generator = torch.Generator().manual_seed(app_config.seed)

    # ------------------------------------------------------------- resuming
    resume = None
    start_step = 0
    best_val, best_step = float("inf"), 0
    if args.resume:
        resume = _load_resume(args.resume, model, model_config, optimizer)
        start_step = resume_step(resume)
        best_val = resume.get("best_val", float("inf"))
        best_step = resume.get("best_step", 0)
        if "torch_rng_state" in resume:
            # Dropout masks come from the global RNG, so it has to continue
            # where the checkpoint left off or the resumed run silently trains
            # with a different dropout sequence. Moved to CPU because
            # set_rng_state rejects an MPS/CUDA tensor, and torch.load applies
            # map_location=device to every tensor in the file.
            torch.set_rng_state(resume["torch_rng_state"].to("cpu", torch.uint8))
        if "generator_state" in resume:
            # The RNG state must be a CPU byte tensor: torch.load moves every
            # tensor to `device`, but Generator.set_state rejects an MPS/CUDA
            # tensor. Fetched here rather than in _load_resume so the fix is
            # local to its only use.
            batch_generator.set_state(
                resume["generator_state"].to("cpu", torch.uint8)
            )
        if start_step >= args.steps:
            raise SystemExit(
                f"ERROR: {args.resume!r} is already at step {start_step:,} and "
                f"--steps is {args.steps:,}.\nRaise --steps above "
                f"{start_step:,} to keep training, or start a fresh run "
                "without --resume."
            )
        print(
            f"RESUMED from {args.resume} at step {start_step:,}/{args.steps:,} "
            f"(best val {best_val:.4f} at step {best_step})"
        )

    def get_batch(split):
        # Reads only the sampled windows out of the memmapped token file: a
        # few hundred KB per batch, whatever the corpus size.
        source = train_store if split == "train" else val_store
        x, y = source.batch(
            app_config.batch_size, model_config.block_size, batch_generator
        )
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss(eval_iters, include_train=True):
        """Average loss over `eval_iters` batches.

        Accumulates on the device and calls .item() once per split: a per-batch
        .item() is a full synchronisation on CUDA, which stalls the pipeline
        for a number we only ever average. `include_train=False` skips the
        train split entirely -- it costs as much as val and is reported, not
        acted on, so on a big run it is often pure overhead.
        """
        model.eval()
        out = {}
        splits = ("train", "val") if include_train else ("val",)
        for split in splits:
            total = torch.zeros((), device=device)
            for i in range(eval_iters):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                total += loss.detach()
            out[split] = (total / max(1, eval_iters)).item()
        model.train()
        return out

    # ---------------------------------------------------------------- train
    print("\nSTAGE 2: Trainig started...")
    start = time.time()
    interrupted = False
    for step in range(start_step, args.steps):
        # The whole body is guarded, not just the update: eval is the slowest
        # part of a step and a Ctrl+C landing there used to abort the run with
        # nothing saved, which is exactly when a user is most likely to press it.
        try:
            # Learning-rate schedule: warmup, then decay toward min_lr.
            lr = get_lr(step, app_config, args.steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            xb, yb = get_batch("train")
            _, loss = model(xb, yb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if app_config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), app_config.grad_clip
                )
            optimizer.step()

            if step % args.eval_every == 0 or step == args.steps - 1:
                stats = estimate_loss(
                    args.eval_iters, include_train=not args.skip_train_eval
                )
                if stats["val"] <= best_val:
                    best_val, best_step = stats["val"], step
                elapsed = time.time() - start
                train_txt = (
                    f"TRAIN {stats['train']:.4f} | " if "train" in stats else ""
                )
                print(
                    f"STEP {step:5d} | LR {lr:.2e} | {train_txt}"
                    f"VAL {stats['val']:.4f} | {elapsed:5.1f}s"
                )

            if args.backup_every and step > 0 and step % args.backup_every == 0:
                path = backup_path(args.out, step)
                _write_resume(
                    path, model, tokenizer, app_config, optimizer, step,
                    best_val, best_step, batch_generator,
                )
                prune_backups(args.out, keep=2)
                print(f"  backup -> {path}")
        except KeyboardInterrupt:
            interrupted = True
            if args.save_on_interrupt:
                # The step's update may or may not have been applied, but
                # restarting at it is always safe: the LR is a pure function of
                # the step number and batches come from a restored generator,
                # so replaying step N is idempotent for the schedule.
                done = step if start_step <= step else start_step
                _write_resume(
                    args.out, model, tokenizer, app_config, optimizer,
                    max(done - 1, start_step - 1), best_val, best_step,
                    batch_generator,
                )
                print(
                    f"\nINTERRUPTED: saved {args.out} at step {done - 1:,}. "
                    f"Resume with --resume {args.out} --steps {args.steps}"
                )
            else:
                print(
                    "\nINTERRUPTED: nothing saved. "
                    "Next time pass --save-on-interrupt to keep the run."
                )
            break

    # ---------------------------------------------------------------- save
    # An interrupted run stops mid-schedule, so "val rose after step N" is not
    # evidence of overfitting -- skip the warning in that case.
    if not interrupted and best_step < args.steps - 1:
        print(
            f"\nWARNING: validation loss was lowest at step {best_step} "
            f"({best_val:.4f}) and rose afterwards -- the model is overfitting.\n"
            "Try more data, a smaller --preset, or fewer --steps."
        )

    if interrupted:
        # --save-on-interrupt already wrote a resumable checkpoint. Do not
        # overwrite it with a "final" bundle claiming a full run, and never
        # crash here on stats that were never measured.
        return

    chosen_name = args.out
    # Keep the interactive rename only when the default name was not overridden.
    if args.out == "my_lm.pth" and os.isatty(0):
        chosen_name = ask_for_name(default_name=args.out)
    if not os.path.splitext(chosen_name)[1]:
        chosen_name += ".pth"

    save_checkpoint(
        chosen_name,
        model,
        tokenizer,
        app_config,
        extra={
            "steps": args.steps,
            "final_train_loss": stats.get("train"),
            "final_val_loss": stats["val"],
            "best_val_loss": best_val,
            "best_step": best_step,
            "data_file": describe_source(args),
        },
    )
    print(
        f"MODEL TRAINING SUCCESS: MODEL BUNDLE SAVED AS '{chosen_name}' "
        f"({os.path.getsize(chosen_name) / 1e6:.1f} MB)"
    )
    print(f"Chat with it:  python3 loader.py {chosen_name}")


def ask_for_name(default_name="my_lm.pth", timeout=45.0):
    print("\nSAVING STAGE:")
    print(
        f"You have {timeout:.0f} seconds to rename your model, otherwise it will "
        f"be saved as '{default_name}'."
    )
    try:
        # inputimeout is optional; it only adds the countdown.
        from inputimeout import TimeoutOccurred, inputimeout

        try:
            answer = inputimeout(
                prompt="Enter model name: ", timeout=timeout
            ).strip()
        except TimeoutOccurred:
            print("\nTIME IS UP!!! Default value applied...")
            return default_name
    except ImportError:
        answer = input("Enter model name (blank = default): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nNO INPUT RECEIVED! Default name applied...")
        return default_name
    return answer or default_name


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted. Nothing was saved.")
        raise SystemExit(130)
    except ValueError as error:
        # Raised by ModelConfig validation, e.g. a bad --n-head value.
        raise SystemExit(f"CONFIG ERROR: {error}")
