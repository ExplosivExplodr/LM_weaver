"""Turn a Hugging Face dataset into training text for trainer.py.

The training format is plain text: one exchange per turn, turns separated by a
blank line, e.g.

    User: Hi
    Bot: Hello! How can I help you today?

Hugging Face conversation datasets store the same information with a json format:
messages ({"role": "user"|"assistant", "content": "..."}). This module converts
that structure into the flat text above, the braces never reach the model,
they are only a container for the turns.

Usage:
    python3 trainer.py --hf-dataset HuggingFaceTB/smoltalk --hf-config everyday-conversations
    python3 trainer.py --hf-dataset HuggingFaceH4/ultrachat_200k --hf-split train_sft
    python3 trainer.py --hf-dataset ./my_local.jsonl      # local file also works
"""
import difflib
import json
import os

# Role names used by different dataset families, mapped onto the two speakers.
USER_ROLES = {"user", "human", "prompter", "question"}
BOT_ROLES = {"assistant", "gpt", "bot", "ai", "answer"}
# Roles whose content is dropped (metadata, not dialogue).
SKIP_ROLES = {"system", "tool", "function", "observation"}

# Column names that hold a message list, most common first.
MESSAGE_COLUMNS = ("messages", "conversations", "conversation")
# Fallback: single-turn datasets with one prompt and one response column.
PROMPT_COLUMNS = ("prompt", "question", "instruction", "input")
RESPONSE_COLUMNS = ("response", "answer", "output", "completion")
# Pretraining corpora (FineWeb, FineWeb-Edu, C4, ...) are not dialogue at all:
# they have one free-form document per row and no instruction/response split.
# These column names are checked after the dialogue layouts and are only used
# by --text-field / example_to_document, never by the conversation path.
DOCUMENT_COLUMNS = ("text", "content", "document", "raw_content")


def _import_datasets():
    try:
        import datasets
    except ImportError:
        raise SystemExit(
            "ERROR: --hf-dataset needs the 'datasets' package.\n"
            "Install it with:  pip install datasets\n"
            "(it is listed in requirements.txt as optional)"
        )
    return datasets


def _import_tokenizers():
    try:
        import tokenizers
    except ImportError:
        raise SystemExit(
            "ERROR: --tokenized-dataset needs the 'tokenizers' package to read "
            "the dataset's own vocabulary.\n"
            "Install it with:  pip install tokenizers"
        )
    return tokenizers


def _import_pyarrow():
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        raise SystemExit(
            "ERROR: --tokenized-dataset needs 'pyarrow' to read parquet shards.\n"
            "Install it with:  pip install pyarrow"
        )
    return parquet


def iter_token_arrays(
    name,
    config=None,
    split="train",
    max_tokens=None,
    max_shards=None,
    column="token_ids",
    streaming=True,
):
    """Yield int32 numpy arrays of pre-tokenized ids from a parquet dataset.

    For corpora that were tokenized *before* the run, such as
    anisoleai/fineweb-tokenized. Nothing is encoded here: the ids are read
    straight from disk, so tokenizing costs zero CPU. That is the whole point
    -- the corpus arrives already in the form the trainer wants.

    The stored dtype is uint16 (52k vocabulary fits in it and halves the bytes
    on disk), but a `TokenStore` is int32, so each array is widened here.
    Passing uint16 through unchanged would produce a file that trains happily
    on garbage: every two ids would be reinterpreted as one int32.

    `max_tokens` / `max_shards` bound the *download*, not just the training
    run: aniseleai/fineweb-tokenized is multiple TB, and `streaming=True`
    pulls each shard on demand, so stopping at the limit means the later
    shards are never fetched.

    Row groups are the unit of streaming, not rows. Each row is one flat block
    of ~1M ids, so yielding per row keeps peak memory at one block instead of
    one shard (2.5 GB) or the whole corpus (terabytes).

    Documents are separated by an <EOS> id inside the stream already, so there
    is nothing to join and no separator to add.
    """
    parquet = _import_pyarrow()
    datasets = _import_datasets()
    dataset = _load_dataset(datasets, name, config, split, streaming)

    total = 0
    produced = 0
    blocks = 0
    for row_group in _iter_row_groups(dataset, parquet, max_shards=max_shards):
        if column not in row_group.column_names:
            raise SystemExit(
                f"ERROR: {name!r} has no {column!r} column (found: "
                f"{', '.join(row_group.column_names) or 'none'}).\n"
                "This dataset may hold text rather than tokens; use "
                "--hf-dataset for a text corpus, or --tokenized-column to name "
                "the id column."
            )
        column_data = row_group[column]
        for value in column_data:
            ids = _to_int32(value)
            if ids.size == 0:
                continue
            # Trim the last block so the corpus ends on the requested limit
            # instead of overshooting by up to a row (~1M ids).
            if max_tokens is not None and total + ids.size > max_tokens:
                ids = ids[: max_tokens - total]
            if ids.size == 0:
                break
            produced += ids.size
            blocks += 1
            yield ids
            total += ids.size
            if max_tokens is not None and total >= max_tokens:
                break
        if max_tokens is not None and total >= max_tokens:
            break

    if produced == 0:
        raise SystemExit(
            f"ERROR: no token ids in {name!r} (split {split!r}, column {column!r}).\n"
            "This dataset may hold text rather than tokens; use --hf-dataset "
            "for a text corpus, or --tokenized-column to name the id column."
        )
    print(
        f"READ {produced:,} token ids from {blocks:,} parquet blocks "
        f"(no encoding needed)"
    )


def _to_int32(value):
    """Widen one token block to a flat int32 numpy array.

    Handles the three shapes a parquet token column can present: a pyarrow
    ChunkedArray (`.to_numpy(zero_copy_only=False)` avoids building a Python
    list of millions of ints first), a plain sequence, or a scalar.
    """
    import numpy as np

    if hasattr(value, "to_numpy"):
        array = value.to_numpy(zero_copy_only=False)
    elif hasattr(value, "flatten") and hasattr(value, "dtype"):
        array = value
    else:
        array = np.asarray(value)
    array = np.asarray(array)
    if array.ndim == 0:
        array = array.reshape(1)
    elif array.ndim > 1:
        array = array.reshape(-1)
    if array.size == 0:
        return np.empty(0, dtype=np.int32)
    if array.dtype == np.int32:
        return array
    # uint16 -> int32 is an exact widening, so no value can change meaning.
    return array.astype(np.int32, copy=False)


def _iter_row_groups(dataset, parquet, max_shards=None):
    """Yield pyarrow tables for each parquet row group of a dataset.

    A streamed HF dataset iterates rows; that is the wrong granularity for a
    token corpus, where each row is one huge list and per-row Python overhead
    is pure waste. Row groups are read directly so the tokens stay in pyarrow
    buffers until they are written.

    `max_shards` stops after that many parquet files. With a streaming
    dataset the files are fetched lazily, so this genuinely caps the download
    rather than reading a capped slice of a fully-downloaded corpus.

    Two dataset shapes are handled: a streaming dataset (parquet read lazily)
    and a loaded one (already converted to an Arrow cache file, which cannot
    be re-read as parquet -- its rows are yielded directly instead).
    """
    # datasets >=2.x exposes the underlying parquet files for a streamed shard.
    try:
        files = dataset._ex_iterable.kwargs["files"]  # noqa: SLF001
    except (AttributeError, KeyError, TypeError):
        files = None
    if files:
        if max_shards is not None:
            files = files[:max_shards]
        for path in files:
            parquet_file = parquet.ParquetFile(path)
            for index in range(parquet_file.num_row_groups):
                yield parquet_file.read_row_group(index)
        return

    paths = _shard_paths(dataset)
    if paths:
        if max_shards is not None:
            paths = paths[:max_shards]
        for path in paths:
            parquet_file = parquet.ParquetFile(path)
            for index in range(parquet_file.num_row_groups):
                yield parquet_file.read_row_group(index)
        return

    # A non-streaming dataset: rows are already decoded from the Arrow cache.
    # Wrap each row so callers see the same {column: value} mapping.
    import pyarrow as pa

    for row in dataset:
        yield pa.table({name: [value] for name, value in row.items()})


def _shard_paths(dataset):
    """Local parquet paths behind a dataset; [] when it was already converted.

    `load_dataset(..., streaming=False)` caches rows as `.arrow`, not
    `.parquet`, so this legitimately returns nothing for that shape. It must
    not return the `.arrow` file: ParquetFile would misread it.
    """
    entries = getattr(dataset, "cache_files", None) or []
    return [
        entry["filename"] for entry in entries
        if str(entry.get("filename", "")).endswith(".parquet")
    ]

def load_tokenizer_from_dataset(name):
    """Load the tokenizer that produced `name`'s ids, from its own repository.

    A tokenized corpus is only meaningful with the vocabulary that made it.
    The ids are indices into *that* BPE, so training with any other tokenizer
    (or a different vocab_size) would produce a model whose embedding rows have
    nothing to do with the tokens it was fed.

    `name` may be a hub repo id or a local path -- either a `tokenizer.json`
    or a directory containing one, which is what makes an offline run possible.
    """
    tokenizers = _import_tokenizers()
    if os.path.isdir(name):
        candidate = os.path.join(name, "tokenizer.json")
        if os.path.exists(candidate):
            name = candidate
    if os.path.exists(name):
        return tokenizers.Tokenizer.from_file(name)

    from huggingface_hub import hf_hub_download
    tokenizer_path = hf_hub_download(
        repo_id=name,
        filename="tokenizer.json",
        repo_type="dataset",
    )
    return tokenizers.Tokenizer.from_file(tokenizer_path)


class HubTokenizer:
    """Adapt a `tokenizers.Tokenizer` to the interface the trainer expects.

    The trainer and `model.py` call `encode(text)` -> list[int],
    `decode(ids)` -> str and read `vocab_size`, which is what CharTokenizer and
    the BPE classes provide. Wrapping keeps that contract so a checkpoint
    trained on a hub vocabulary loads through the same code path as any other.
    """

    def __init__(self, tokenizer, name, eos_id=None):
        self.tokenizer = tokenizer
        self.name = name
        # The real vocabulary is base vocab + added tokens, and the embedding
        # must be exactly this tall or ids fall off the end of the table.
        self.vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
        self.eos_id = eos_id if eos_id is not None else self._find_eos()

    def _find_eos(self):
        """Locate EOS by name; the corpus uses it as the document separator."""
        for candidate in ("<EOS>", "<eos>", "</s>", "<|endoftext|>"):
            found = self.tokenizer.token_to_id(candidate)
            if found is not None:
                return found
        return None

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(
            [int(i) for i in ids], skip_special_tokens=False
        )

    def unknown_chars(self, text):
        """Characters in text this vocabulary cannot represent.

        The loader calls this on every prompt to warn about out-of-vocabulary
        input, so it has to exist. A byte-level BPE covers all 256 bytes so
        nothing is ever unknown; a word- or token-level vocabulary can hit
        characters that were never in its alphabet.

        The encoding is lossless if every character survives the round trip,
        so that is what we test -- one encode/decode rather than a per-char
        lookup, which would be wrong for multi-character tokens.
        """
        if not text:
            return []
        try:
            ids = self.encode(text)
            if self.decode(ids) == text:
                return []
            return sorted({c for c in text if self.decode(self.encode(c)) != c})
        except Exception:
            # An unknown token raises instead of silently dropping the text.
            # Report the characters rather than dying in the chat loop.
            return sorted(set(text))

    def to_dict(self):
        """Serialise the tokenizer *inline* so the checkpoint is self-contained.

        Storing only the repo name would make the checkpoint depend on the hub
        staying reachable and unchanged; a tokenized corpus has no other way to
        recover its vocabulary. `to_str()` is the whole tokenizer.json.
        """
        return {
            "type": "hub",
            "name": self.name,
            "eos_id": self.eos_id,
            "tokenizer_json": self.tokenizer.to_str(),
        }

    @classmethod
    def from_dict(cls, saved):
        tokenizers = _import_tokenizers()
        raw = tokenizers.Tokenizer.from_str(saved["tokenizer_json"])
        return cls(raw, saved.get("name", "<checkpoint>"), saved.get("eos_id"))

    def __repr__(self):
        return f"HubTokenizer({self.name!r}, vocab={self.vocab_size:,})"


def _find_column(example, candidates):
    for name in candidates:
        if name in example and example[name] is not None:
            return name
    return None


def _normalise_messages(raw):
    """Extract [(speaker, text), ...] from a dataset's message list.

    Handles both shapes seen in the wild:
      * {"role": "user", "content": "..."}   (smoltalk, ultrachat, OpenAI)
      * {"from": "human", "value": "..."}    (ShareGPT style)
    """
    turns = []
    for message in raw:
        if not isinstance(message, dict):
            continue
        role = message.get("role") or message.get("from") or message.get("sender")
        content = message.get("content")
        if content is None:
            content = message.get("value") or message.get("text")
        if role is None or content is None:
            continue
        role = str(role).lower()
        text = str(content).strip()
        if not text:
            continue
        if role in USER_ROLES:
            turns.append(("User", text))
        elif role in BOT_ROLES:
            turns.append(("Bot", text))
        # SKIP_ROLES and anything unknown are dropped rather than mislabelled.
    return turns


def _format_turns(turns):
    """Render [(speaker, text)] as one blank-line-separated exchange."""
    lines = []
    for speaker, text in turns:
        # Collapse internal newlines: the blank line is the turn separator.
        flat = " ".join(text.split())
        lines.append(f"{speaker}: {flat}")
    return "\n".join(lines)


def example_to_text(example):
    """Convert one dataset row to training text, or None if it has no dialogue.

    This is the base-model format (``User:`` / ``Bot:``), unchanged from before
    the chat template existed: existing base corpora and checkpoints keep
    meaning exactly what they did.
    """
    column = None
    for name in MESSAGE_COLUMNS:
        if name in example and isinstance(example[name], list):
            column = name
            break
    if column is not None:
        turns = _normalise_messages(example[column])
    else:
        prompt_col = _find_column(example, PROMPT_COLUMNS)
        response_col = _find_column(example, RESPONSE_COLUMNS)
        if prompt_col is None or response_col is None:
            return None
        turns = [
            ("User", str(example[prompt_col])),
            ("Bot", str(example[response_col])),
        ]
    if len(turns) < 2:
        return None
    return _format_turns(turns)


def example_to_turns(example):
    """Convert one dataset row to [(role, text), ...], or None.

    Unlike `example_to_text` this keeps structured roles ("user" /
    "assistant" / "system") and original whitespace, which is what the chat
    template needs. `example_to_text` stays for the base-model path, where a
    flat transcript is exactly right.
    """
    column = None
    for name in MESSAGE_COLUMNS:
        if name in example and isinstance(example[name], list):
            column = name
            break
    if column is not None:
        turns = _structured_messages(example[column])
    else:
        prompt_col = _find_column(example, PROMPT_COLUMNS)
        response_col = _find_column(example, RESPONSE_COLUMNS)
        if prompt_col is None or response_col is None:
            return None
        turns = [
            ("user", str(example[prompt_col]).strip()),
            ("assistant", str(example[response_col]).strip()),
        ]
    if sum(1 for role, _ in turns if role == "assistant") < 1:
        return None
    return turns


def _structured_messages(raw):
    """Like _normalise_messages, but keeping the three chat roles."""
    turns = []
    for message in raw:
        if not isinstance(message, dict):
            continue
        role = message.get("role") or message.get("from") or message.get("sender")
        content = message.get("content")
        if content is None:
            content = message.get("value") or message.get("text")
        if role is None or content is None:
            continue
        key = str(role).strip().lower()
        text = str(content).strip()
        if not text:
            continue
        if key in USER_ROLES:
            turns.append(("user", text))
        elif key in BOT_ROLES:
            turns.append(("assistant", text))
        elif key in ("system", "developer", "instruction"):
            # A system prompt is kept: the chat template has a slot for it.
            turns.append(("system", text))
        # Anything else is dropped rather than mislabelled.
    return turns


def example_to_document(example, text_field=None):
    """Return the raw document text of one pretraining row, or None.

    This is the non-dialogue path used for corpora like FineWeb-Edu, whose
    rows are ``{"text": "...", "url": ..., "score": ...}``. Nothing is
    reformatted: a base model should see the prose as written, so no ``User:``
    / ``Bot:`` prefixes are added and internal newlines are kept.

    `text_field` names the column explicitly (``--text-field``); without it the
    DOCUMENT_COLUMNS names are tried in order.
    """
    if text_field is not None:
        value = example.get(text_field)
        if value is None:
            return None
        text = str(value).strip()
        return text or None
    name = _find_column(example, DOCUMENT_COLUMNS)
    if name is None:
        return None
    text = str(example[name]).strip()
    return text or None


def is_dialogue_example(example):
    """True if the row carries a conversation, i.e. example_to_text can work."""
    return example_to_text(example) is not None


def iter_document_corpus(
    name,
    config=None,
    split="train",
    max_examples=None,
    text_field=None,
    min_chars=0,
    streaming=True,
):
    """Yield documents from a pretraining dataset, one at a time.

    This is the memory-safe counterpart of `load_document_corpus`: that one
    returns a single string and therefore needs the whole corpus in RAM twice
    over (once as a list of strings, once as the joined result). FineWeb-Edu's
    sample-10BT is ~40 GB of text, which is exactly how a training run gets
    OOM-killed at 180 GB RSS before it reaches the GPU. Yielding rows keeps peak
    memory at one document.

    Documents are separate items, *not* joined with a blank line; the caller
    supplies the separator. That keeps the separator visible at the point where
    text is actually written, so a streamed corpus can reproduce the exact byte
    sequence `"\\n\\n".join(parts)` would have produced.
    """
    datasets = _import_datasets()
    dataset = _load_dataset(datasets, name, config, split, streaming)

    kept, skipped = 0, 0
    for row in dataset:
        text = example_to_document(row, text_field=text_field)
        if text is None or len(text) < min_chars:
            skipped += 1
            continue
        kept += 1
        yield text
        if max_examples is not None and kept >= max_examples:
            break

    if kept == 0:
        raise SystemExit(
            f"ERROR: no usable documents in {name!r} (split {split!r}).\n"
            "Rows were skipped because the text column was missing or shorter "
            "than --min-chars.\n"
            f"Columns tried: {', '.join(DOCUMENT_COLUMNS)}. "
            "If the text lives elsewhere, pass --text-field COLUMN."
        )

def load_document_corpus(
    name,
    config=None,
    split="train",
    max_examples=None,
    text_field=None,
    min_chars=0,
    streaming=True,
):
    """Load a pretraining dataset (FineWeb-Edu, C4, ...) as one big text blob.

    Separate from `load_hf_corpus` because that function only understands
    conversations: it looks for a message list or a prompt/response pair, and
    a FineWeb-Edu row has neither, so every row would be silently skipped and
    the run would abort with "no usable conversations".

    Documents are joined with a blank line, which is also what the trainer's
    blank-line turn separator expects for a base corpus.

    WARNING: this holds the whole corpus in RAM twice -- once as the list of
    documents and once as the joined string -- so it is only suitable for small
    corpora. The trainer streams with `iter_document_corpus` instead. This
    remains for callers that genuinely want a single string (tests, notebooks).
    """
    parts = list(
        iter_document_corpus(
            name,
            config=config,
            split=split,
            max_examples=max_examples,
            text_field=text_field,
            min_chars=min_chars,
            streaming=streaming,
        )
    )
    chars = sum(len(part) for part in parts)
    print(
        f"Loaded {len(parts):,} documents ({chars / 1e6:.1f} MB of text) "
        f"from {name!r}"
        + (f" [{config}]" if config else "")
        + f" split={split!r}"
    )
    return "\n\n".join(parts)


def _dataset_hint(name, error):
    return (
        f"ERROR: could not load dataset {name!r}:\n{error}\n\n"
        "Check the dataset id, and list its configs with:\n"
        f"  python3 -c \"from datasets import get_dataset_config_names as g;"
        f" print(g('{name}'))\""
    )


def _pick_config_hint(configs, wanted=None):
    """Suggest the closest config name for a typo, or None."""
    if not configs:
        return None
    if wanted:
        pool = configs
        target = wanted.lower()
        best = max(pool, key=lambda c: difflib.SequenceMatcher(
            None, target, c.lower()).ratio())
        return best
    return configs[0]


def _describe_missing_config(name, configs):
    """A short, copy-pasteable error when a dataset needs a config name."""
    shown = configs[:12]
    more = f" (and {len(configs) - len(shown)} more)" if len(configs) > len(shown) else ""
    suggestion = _pick_config_hint(configs)
    return (
        f"ERROR: {name!r} contains {len(configs)} subsets and has no default,\n"
        "so --hf-config is required.\n\n"
        f"Available: {', '.join(shown)}{more}\n\n"
        f"Try:\n  python3 trainer.py --hf-dataset {name} "
        f"--hf-config {suggestion}"
    )


def _describe_bad_config(name, configs, wanted):
    """A short error when --hf-config doesn't exist (usually a typo)."""
    suggestion = _pick_config_hint(configs, wanted)
    hint = f"\nDid you mean {suggestion!r}?" if suggestion else ""
    shown = ", ".join(configs[:12])
    return (
        f"ERROR: {name!r} has no subset called {wanted!r}.{hint}\n"
        f"Available: {shown}"
    )


def _available_configs(datasets, name):
    """Best-effort list of a dataset's config names; [] if unknown."""
    try:
        return list(datasets.get_dataset_config_names(name) or [])
    except Exception:
        return []


def _load_dataset(datasets, name, config, split, streaming):
    """Call load_dataset, turning Hub errors into actionable messages.

    A dataset with a single default config works without --hf-config; one
    with many configs (smoltalk) refuses to load until you name one, so we
    look the list up and say which to pass instead of echoing Hub output.
    """
    kwargs = {"split": split, "streaming": streaming}
    if config:
        kwargs["name"] = config
    try:
        return datasets.load_dataset(name, **kwargs)
    except Exception as error:
        message = str(error)
        # The Hub's own message for "you must choose a config".
        needs_config = "Config name is missing" in message
        if needs_config or ("BuilderConfig" in message and "not found" in message):
            configs = _available_configs(datasets, name)
            if config:
                if configs:
                    raise SystemExit(_describe_bad_config(name, configs, config))
            elif configs:
                raise SystemExit(_describe_missing_config(name, configs))
        raise SystemExit(_dataset_hint(name, error))


def load_hf_corpus(
    name,
    config=None,
    split="train",
    max_examples=None,
    streaming=True,
):
    """Download (or open) a dataset and return it as training text."""
    datasets = _import_datasets()
    dataset = _load_dataset(datasets, name, config, split, streaming)

    examples, skipped = [], 0
    for row in dataset:
        text = example_to_text(row)
        if text is None:
            skipped += 1
            continue
        examples.append(text)
        if max_examples is not None and len(examples) >= max_examples:
            break

    if not examples:
        raise SystemExit(
            f"ERROR: no usable conversations in {name!r} (split {split!r}).\n"
            "The dataset may not contain a message list. Try another split, or "
            "export it to text yourself and pass it via --data."
        )

    print(
        f"Loaded {len(examples):,} conversations from {name!r}"
        + (f" [{config}]" if config else "")
        + f" split={split!r}"
        + (f" (skipped {skipped:,} rows without dialogue)" if skipped else "")
    )
    return "\n\n".join(examples)


def load_jsonl_corpus(path, max_examples=None, text_field=None, min_chars=0,
                      as_documents=False):
    """Read a local .jsonl/.json file of conversations or documents.

    `as_documents` (from --pretrain) switches to the plain-text path, for a
    FineWeb-Edu shard downloaded to disk: each row's text column is taken
    verbatim instead of being searched for dialogue.
    """
    examples = []
    with open(path, "r", encoding="utf-8") as handle:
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
            if not isinstance(row, dict):
                continue
            if as_documents:
                text = example_to_document(row, text_field=text_field)
                if text is None or len(text) < min_chars:
                    continue
                examples.append(text)
            else:
                text = example_to_text(row)
                if text is None:
                    continue
                examples.append(text)
            if max_examples is not None and len(examples) >= max_examples:
                break
    if not examples:
        raise SystemExit(
            f"ERROR: no usable {'documents' if as_documents else 'conversations'}"
            f" found in '{path}'."
        )
    print(
        f"Loaded {len(examples):,} "
        f"{'documents' if as_documents else 'conversations'} from '{path}'"
    )
    return "\n\n".join(examples)
