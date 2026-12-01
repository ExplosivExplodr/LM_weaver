"""Tokenize a corpus in parallel and stream it to disk.

`encode()` is pure Python, so it is limited by the GIL: one core does all the
work no matter how many are idle. The trainer therefore splits the corpus into
large text chunks and hands them to a *process* pool; each worker encodes a
chunk and streams the ids back to the parent, which appends them to the token
file. Nothing is ever concatenated into one big string, so memory stays flat.

The split points matter: a chunk boundary must fall on a newline so that no
word is cut in half between workers (a cut word would tokenize differently from
how it was learned). `split_text` only ever breaks on '\\n', and drops a word
only when it would straddle the boundary, which cannot happen for text whose
turns are newline-separated the way --data and --hf-dataset produce.
"""
import multiprocessing as mp
import os

# Text per task. Large enough that pickling overhead is negligible, small
# enough that workers stay balanced. ~1 MB is roughly 1s of encoding.
CHUNK_CHARS = 1_000_000


def default_workers():
    """Leave one core for the main process, which is mostly doing I/O."""
    return max(1, (os.cpu_count() or 1))


def split_text(text, chunk_chars=CHUNK_CHARS):
    """Cut `text` into ~chunk_chars pieces, breaking only at newlines.

    Never splits a word, so every chunk tokenizes exactly as it would have in
    the whole-corpus encode.
    """
    if len(text) <= chunk_chars:
        yield text
        return
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_chars
        if end >= length:
            yield text[start:]
            return
        # Prefer a blank line (a turn boundary), otherwise any newline.
        boundary = text.rfind("\n\n", start + chunk_chars // 2, end)
        if boundary == -1:
            boundary = text.rfind("\n", start + chunk_chars // 2, end)
        if boundary == -1:
            # No newline in half a chunk: pathological (one huge line). Fall
            # back to the hard cut so we still make progress.
            boundary = end
        yield text[start:boundary + 1]
        start = boundary + 1


# --------------------------------------------------------------- the worker
# Module-level state so a forked child does not need to unpickle the tokenizer
# for every task. The parent assigns it before creating the pool, so 'fork'
# children inherit a working reference and 'spawn' children get it via the
# initializer's argument (which pickles it once per worker, not per task).
_WORKER_TOKENIZER = None


def _init_worker(tokenizer=None):
    global _WORKER_TOKENIZER
    if tokenizer is not None:
        _WORKER_TOKENIZER = tokenizer


def _encode_chunk(text):
    """Worker entry point: text -> list of ids."""
    worker = _WORKER_TOKENIZER
    if worker is None:  # pragma: no cover - guarded by the parent setting it
        raise RuntimeError(
            "encode_parallel worker started without a tokenizer; this is a bug"
        )
    return worker.encode(text)


def encode_parallel(chunks, tokenizer, workers=None, chunksize=4):
    """Yield id lists for each text chunk, encoded by a process pool.

    Falls back to plain single-process encoding when `workers` is 1 or when a
    pool cannot be started (some sandboxes forbid semaphores).
    """
    workers = workers or default_workers()
    if workers <= 1:
        for chunk in chunks:
            yield tokenizer.encode(chunk)
        return

    # The parent must hold the reference *before* forking: fork children copy
    # the parent's memory, so this is what lets them encode without pickling
    # the tokenizer per task.
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = tokenizer

    methods = mp.get_all_start_methods()
    method = "fork" if "fork" in methods else "spawn"
    context = mp.get_context(method)
    # 'fork' inherits the module global; 'spawn' re-imports the module, so the
    # tokenizer has to travel through initargs there.
    args = (None if method == "fork" else tokenizer,)
    try:
        pool = context.Pool(workers, initializer=_init_worker, initargs=args)
    except (OSError, ValueError):
        # No process support here; correctness beats parallelism.
        for chunk in chunks:
            yield tokenizer.encode(chunk)
        return
    with pool:
        yield from pool.imap(_encode_chunk, chunks, chunksize=chunksize)
