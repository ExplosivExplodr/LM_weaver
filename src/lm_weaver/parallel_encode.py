"""Tokenize a corpus in parallel and stream it to disk.

`encode()` is pure Python, so it is limited by the GIL: one core does all the
work no matter how many are idle. The trainer therefore splits the corpus into
large text chunks and hands them to a *process* pool; each worker encodes a
chunk and streams the ids back to the parent, which appends them to the token
file. Nothing is ever concatenated into one big string, so memory stays flat.

The split points matter: a chunk boundary must fall where the tokenizer would
have split anyway, so no word is cut in half between workers (a cut word would
tokenize differently from how it was learned). `split_text` breaks immediately
*before* a whitespace run -- preferring a blank line, then any newline, then
any single separator -- which is exactly the position the chunking rule treats
as a word boundary. See `split_text` for why cutting *after* whitespace instead
silently corrupts the ids.
"""
import multiprocessing as mp
import os

# Text per task. Large enough that pickling overhead is negligible, small
# enough that workers stay balanced.
#
# Smaller chunks are now preferable: tiktoken's `encode_batch` parallelises
# across the strings in one call, and measured throughput on a 1 MB sample was
# 97 MB/s with 100k-char strings vs 51 MB/s for a single huge string. Two
# levels of batching recover the per-task efficiency: BATCH_CHUNKS chunks make
# one task (~500k chars), and `chunksize` tasks go to a worker per dispatch.
CHUNK_CHARS = 100_000
BATCH_CHUNKS = 5

# tiktoken's `encode_batch` defaults to 8 threads per call regardless of the
# machine, and measured throughput stops improving past ~4 (34 MB/s at 1
# thread, 62 at 2, 96 at 4, 91 at 8, 94 at 10). Cap single-process encoding at
# the knee so a wide machine does not spend 8 threads to gain nothing.
TIKTOKEN_THREAD_CAP = 4

# Encoding is memory-bandwidth bound, not core bound: measured throughput
# plateaus at ~4 workers and adding more buys nothing. 1 worker = 35 MB/s,
# 4 workers = 88 MB/s, 8 workers = 92 MB/s, 10 workers = 92 MB/s (a 10-core
# machine). Past the plateau each extra process only adds a fork, a warm-up and
# ~13 MB of copy-on-write, so the default is capped instead of using every core.
# A 96-core EPYC would otherwise start 96 processes to go no faster than 8.
DEFAULT_WORKER_CAP = 8


def default_workers():
    """Enough workers to saturate memory bandwidth, not one per core.

    See `DEFAULT_WORKER_CAP`: throughput plateaus early, so this deliberately
    does not return `os.cpu_count()`. Pass `--tokenize-workers N` to override.
    """
    return max(1, min(os.cpu_count() or 1, DEFAULT_WORKER_CAP))


def split_text(text, chunk_chars=CHUNK_CHARS):
    """Cut `text` into ~chunk_chars pieces without ever cutting a word.

    Every chunk tokenizes exactly as it would have inside the whole-corpus
    encode, so chunked and serial ids are identical. That property is what
    makes the process pool safe: a worker must never see a half word, because
    it would merge differently from the way the vocabulary was learned.

    The boundary must fall **immediately before** a whitespace run, never after
    one. That is subtle and it is why this function was wrong before: the
    tokenizer's chunking rule makes the last character of a whitespace run lead
    the *next* word ('a\\nb' -> 'a' | '\\nb'), and a whitespace run at the very
    end of a string stands alone instead ('a\\n' -> 'a' | '\\n'). So cutting
    after whitespace changes that whitespace from leading to trailing, and the
    first word of the next chunk tokenizes differently.

    Boundaries are tried in order of preference, each falling on the start of a
    whitespace run (so the whole run travels with the right-hand chunk):
      1. a blank line, the natural document/turn break;
      2. any newline;
      3. the whitespace before the last word (long single-line prose);
      4. a hard cut, only for one unbroken run longer than a whole chunk.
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
        # Never look further back than halfway, or chunks shrink to nothing
        # on pathological input and the loop stops making progress.
        floor = start + chunk_chars // 2
        boundary = -1
        for separator in ("\n\n", "\n"):
            boundary = _boundary_before_separator(text, floor, end, separator)
            if boundary != -1:
                break
        if boundary == -1:
            # No newline in this chunk: break at the last word start instead.
            boundary = _last_word_start(text, floor, end)
        if boundary <= start:
            # No safe boundary in the window (one unbroken run longer than
            # chunk_chars//2, or chunk_chars so small that no word ends inside
            # it). The cut is unavoidable; `end` is always > start, so the
            # loop is guaranteed to advance.
            boundary = end
        yield text[start:boundary]
        start = boundary


def iter_document_chunks(documents, chunk_chars=CHUNK_CHARS, separator="\n\n"):
    """Yield chunk strings from a *stream* of documents, memory stays bounded.

    This is the streaming counterpart of ``split_text("\\n\\n".join(docs))`` and
    is the reason a 40 GB corpus can now be tokenized at all: the caller never
    materialises the corpus, and peak memory is ~`chunk_chars` characters
    instead of the whole text (plus its doubled joined copy).

    Two properties are preserved exactly, because either one breaking would
    silently change the token ids:

      * Documents are separated by `separator`, byte for byte what
        ``"\\n\\n".join(docs)`` produces.
      * Every yielded chunk is encoded as it would be inside the whole corpus,
        so chunked ids equal serial ids. Pieces cut from one document use
        `split_text`, which only ever cuts before a whitespace run.

    A document is appended to a buffer until the buffer is big enough to cut,
    then `split_text` drains it while keeping a tail: the tail starts at a safe
    boundary, so the next document is appended to text that can still be
    re-split correctly. The final flush uses the same rule, so a document that
    spans the end of the corpus is not truncated.
    """
    buffer = ""
    started = False
    for document in documents:
        # The separator belongs *between* documents, so it must be added before
        # the document that follows it -- never after the last one. Appending it
        # lazily keeps the stream byte-identical to "\n\n".join(docs).
        buffer = buffer + separator + document if started else document
        started = True
        if len(buffer) < 2 * chunk_chars:
            continue
        # Cut everything except a tail that is still safely re-splittable.
        pieces = list(split_text(buffer, chunk_chars))
        # Hold back the last piece as the tail: it is small and ends on a safe
        # boundary, so the next document continues it without a bad cut.
        tail = pieces.pop() if pieces else ""
        for piece in pieces:
            yield piece
        buffer = tail
    if buffer:
        yield from split_text(buffer, chunk_chars)


def _boundary_before_separator(text, floor, end, separator):
    """Index where `separator` starts, searching backwards in text[floor:end].

    The returned position is the separator's first character, so cutting there
    leaves the whole run at the front of the next chunk. Returns -1 if the
    separator does not occur, or only occurs inside an existing run of
    whitespace (cutting there would split the run, orphaning a lone separator
    at the end of the left chunk).
    """
    position = text.rfind(separator, floor, end)
    while position != -1:
        # position must be the START of the run, not inside it.
        if position == 0 or not text[position - 1].isspace():
            return position
        # Search again strictly to the LEFT of this match. Stepping by the
        # separator length (not by 1) guarantees progress: rfind's end bound is
        # exclusive, so a candidate can never repeat.
        position = text.rfind(separator, floor, position + len(separator) - 1)
    return -1


def _last_word_start(text, floor, end):
    """Index of the last safe boundary in text[floor:end], or -1.

    A "word start" is a non-whitespace character preceded by whitespace. But
    the cut must go at the *whitespace* immediately before that word, not at
    the word itself: the last whitespace character of a run leads the following
    word ('a\\nb' -> 'a' | '\\nb'), so it has to travel with the right-hand
    chunk. Cutting at the word instead would leave that whitespace at the end
    of the left chunk, where it is a trailing run and stands alone.

    Only a run whose final character is the boundary position is safe, so we
    step back over any earlier whitespace in the same run.
    """
    for i in range(end - 1, floor, -1):
        if not text[i].isspace() and text[i - 1].isspace():
            return i - 1
    return -1


# --------------------------------------------------------------- the worker
# Module-level state so a forked child does not need to unpickle the tokenizer
# for every task. The parent assigns it before creating the pool, so 'fork'
# children inherit a working reference and 'spawn' children get it via the
# initializer's argument (which pickles it once per worker, not per task).
_WORKER_TOKENIZER = None
# Threads per worker for tiktoken's internal batching. Set by the parent so a
# pool of N workers splits the cores instead of each worker asking for 8.
_WORKER_THREADS = None


def _init_worker(tokenizer=None, threads=None):
    global _WORKER_TOKENIZER, _WORKER_THREADS
    if tokenizer is not None:
        _WORKER_TOKENIZER = tokenizer
    _WORKER_THREADS = threads


def _encode_batch_with(tokenizer, texts, num_threads=None):
    """Encode a list of texts with `tokenizer`, using its batched path if any."""
    encode_many = getattr(tokenizer, "encode_many", None)
    if encode_many is None or len(texts) == 1:
        return [tokenizer.encode(text) for text in texts]
    return encode_many(texts, num_threads=num_threads)


def _encode_chunk(text):
    """Worker entry point: text -> list of ids."""
    worker = _WORKER_TOKENIZER
    if worker is None:  # pragma: no cover - guarded by the parent setting it
        raise RuntimeError(
            "encode_parallel worker started without a tokenizer; this is a bug"
        )
    return worker.encode(text)


def _encode_batch(texts):
    """Worker entry point: list of texts -> list of id lists.

    Encoding several chunks per task is what makes tiktoken's `encode_batch`
    pay off: it parallelises across the strings in one call, so a task
    carrying one string gets no benefit. Order is preserved, so the caller
    still sees chunks in corpus order.
    """
    worker = _WORKER_TOKENIZER
    if worker is None:  # pragma: no cover - guarded by the parent setting it
        raise RuntimeError(
            "encode_parallel worker started without a tokenizer; this is a bug"
        )
    return _encode_batch_with(worker, texts, num_threads=_WORKER_THREADS)


def _grouped(chunks, size):
    """Group an iterable into lists of at most `size` items.

    Groups are formed lazily as chunks arrive, so a streamed corpus is never
    buffered beyond one group.
    """
    batch = []
    for chunk in chunks:
        batch.append(chunk)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def encode_parallel(chunks, tokenizer, workers=None, chunksize=4,
                    batch_chunks=BATCH_CHUNKS, threads_per_worker=None):
    """Yield id lists for each text chunk, encoded by a process pool.

    Two levels of batching, both of which matter on a many-core machine:

    - `batch_chunks` chunks go into one task, so a worker calls tiktoken's
      `encode_batch` on several strings at once (its internal threading only
      engages with multiple strings).
    - `chunksize` tasks go to a worker per dispatch, so per-task pickling
      cost stays low relative to the work.

    `threads_per_worker` defaults to `available cores / workers` so the pool
    and tiktoken's internal thread pool divide the machine instead of both
    claiming it. Order is always preserved. Falls back to plain
    single-process encoding when `workers` is 1 or when a pool cannot be
    started (some sandboxes forbid semaphores).
    """
    workers = workers or default_workers()
    cores = os.cpu_count() or 1
    if workers <= 1:
        threads = threads_per_worker or min(cores, TIKTOKEN_THREAD_CAP)
        for batch in _grouped(chunks, max(1, batch_chunks)):
            for ids in _encode_batch_with(tokenizer, batch, num_threads=threads):
                yield ids
        return

    if threads_per_worker is None:
        threads_per_worker = max(1, cores // workers)

    # The parent must hold the reference *before* forking: fork children copy
    # the parent's memory, so this is what lets them encode without pickling
    # the tokenizer per task.
    global _WORKER_TOKENIZER, _WORKER_THREADS
    _WORKER_TOKENIZER = tokenizer
    _WORKER_THREADS = threads_per_worker

    methods = mp.get_all_start_methods()
    method = "fork" if "fork" in methods else "spawn"
    context = mp.get_context(method)
    # 'fork' inherits the module globals; 'spawn' re-imports the module, so the
    # tokenizer has to travel through initargs there.
    args = (None if method == "fork" else tokenizer, threads_per_worker)
    try:
        pool = context.Pool(workers, initializer=_init_worker, initargs=args)
    except (OSError, ValueError):
        # No process support here; correctness beats parallelism.
        for chunk in chunks:
            yield tokenizer.encode(chunk)
        return
    with pool:
        for group in pool.imap(
            _encode_batch, _grouped(chunks, max(1, batch_chunks)),
            chunksize=chunksize,
        ):
            for ids in group:
                yield ids
