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
    tok.add_argument("--vocab-size", type=int, default=32768,
                     help="BPE vocabulary size (default 32768, Qwen-scale)")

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
    train.add_argument("--shuffle-repeats", type=int,
                       help="DEPRECATED, expands the corpus in RAM: use "
                            "--data-repeats instead")
    train.add_argument("--data-repeats", type=int,
                       help="how many times each token is seen per epoch "
                            "(replaces --shuffle-repeats; no extra memory)")
    train.add_argument("--tokenize-workers", type=int,
                       help="processes used to tokenize (default: all cores)")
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
    if args.hf_dataset:
        where = args.hf_dataset
        if args.hf_config:
            where += f" [{args.hf_config}]"
        return f"{where} split={args.hf_split!r}"
    return args.data or "train_data.txt"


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

    key = f"{describe_source(args)}|{args.tokenizer}|{args.vocab_size}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    cache_dir = os.path.join(tempfile.gettempdir(), "lm_weaver_tokens")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"tokens-{digest}.bin")


def _build_token_store(text, tokenizer, token_path, args, app_config):
    """Tokenize `text` into `token_path` (reusing it when valid), then open it."""
    from .parallel_encode import encode_parallel, split_text
    from .token_store import TokenStore, write_tokens

    meta_path = token_path + ".meta"
    expected_meta = str(len(text))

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
    state = {"last": 0.0}

    def show(total):
        # Print at most ~10 progress lines instead of one per chunk.
        now = time.time()
        if now - state["last"] < 2.0:
            return
        state["last"] = now
        pct = 100.0 * total / max(len(text), 1)
        print(
            f"  tokenized {total:,} tokens ({pct:5.1f}%) in "
            f"{now - started:.0f}s",
            flush=True,
        )

    chunks = split_text(text)
    encoded = encode_parallel(chunks, tokenizer, workers=workers)
    n_tokens = write_tokens(token_path, encoded, progress=show)
    elapsed = time.time() - started
    with open(meta_path, "w", encoding="utf-8") as handle:
        handle.write(expected_meta)

    if n_tokens == 0:
        raise SystemExit("ERROR: tokenizer produced no tokens for this corpus.")
    mb = len(text) / 1e6
    print(
        f"TOKENIZED {n_tokens:,} tokens in {elapsed:.1f}s "
        f"({mb / max(elapsed, 1e-9):.2f} MB/s, "
        f"{n_tokens / max(elapsed, 1e-9):,.0f} tok/s)"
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

    print(f"STAGE 1: IMPORTING TRAINING DATA FROM {describe_source(args)}...")
    text = read_training_text(args)
    n_chars = load_corpus(text, model_config.block_size, source=describe_source(args))
    print(f"DATA CONFIGURED! TOTAL ANALYZED CHARS: {n_chars:,}")

    tokenizer = build_tokenizer(text, args.tokenizer, args.vocab_size)
    model_config = model_config.replace(vocab_size=tokenizer.vocab_size)
    print(
        f"TOKENIZER: {type(tokenizer).__name__} | vocab={tokenizer.vocab_size:,}"
    )

    # -------------------------------------------------- tokenize to disk
    # The raw text is released as soon as its chunks have been handed to the
    # workers, so peak memory is a few chunks rather than the whole corpus.
    token_path = args.token_cache or _default_token_path(args)
    store, n_tokens = _build_token_store(
        text, tokenizer, token_path, args, app_config
    )
    del text  # the token file is the corpus from here on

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

    def get_batch(split):
        # Reads only the sampled windows out of the memmapped token file: a
        # few hundred KB per batch, whatever the corpus size.
        source = train_store if split == "train" else val_store
        x, y = source.batch(
            app_config.batch_size, model_config.block_size, batch_generator
        )
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss(eval_iters):
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(eval_iters)
            for i in range(eval_iters):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                losses[i] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # ---------------------------------------------------------------- train
    best_val, best_step = float("inf"), 0
    print("\nSTAGE 2: Trainig started...")
    start = time.time()
    for step in range(args.steps):
        # Learning-rate schedule: warmup, then decay toward min_lr.
        lr = get_lr(step, app_config, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if app_config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), app_config.grad_clip)
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps - 1:
            stats = estimate_loss(args.eval_iters)
            if stats["val"] <= best_val:
                best_val, best_step = stats["val"], step
            elapsed = time.time() - start
            print(
                f"STEP {step:5d} | LR {lr:.2e} | TRAIN {stats['train']:.4f} "
                f"| VAL {stats['val']:.4f} | {elapsed:5.1f}s"
            )

    # ---------------------------------------------------------------- save
    if best_step < args.steps - 1:
        print(
            f"\nWARNING: validation loss was lowest at step {best_step} "
            f"({best_val:.4f}) and rose afterwards -- the model is overfitting.\n"
            "Try more data, a smaller --preset, or fewer --steps."
        )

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
            "final_train_loss": stats["train"],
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
