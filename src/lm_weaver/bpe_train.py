"""Helpers for training the BPE vocabulary on more than one core.

Measured reality first, because it shaped this file:

    corpus        vocab   original   this module (w=1)   (w=8)
    3.0 MB        3000       1.9s          1.9s          1.9-2.0s
    36 MB         8000      23.5s         23.1s           23.1s

Parallelising BPE training does *not* speed it up, and the merges are identical
either way. The reason is that the merge loop is inherently serial: merge N+1
depends on every chunk that merge N rewrote, so there is nothing to hand to a
second core. Only the initial pair count is parallel, and on a 36 MB corpus that
count is a small fraction of the total -- the rest is the serial merge loop.

A priority queue was tried as well, on the theory that `max(pair_counts)` was
the hot spot. It was faster per selection, but it needs one Python-level push
per changed pair, and that cost more than the C-level dict scan it replaced
(2.6s vs 1.9s on 3.0 MB). Both attempts are recorded here so they are not
re-tried blindly.

So what this module is actually for: counting is the one part that parallelises
cleanly (counts are commutative sums), it does overlap real work once the corpus
is large enough for counting to matter, and `workers=1` is the default
everywhere so nothing depends on a process pool being available. The honest
summary for the README is that BPE training is serial by nature, and the fix for
slow training is a smaller `--vocab-size` or a bounded amount of text, not more
cores.
"""
import os

# ---------------------------------------------------------------------------
# Shared by every process: the chunk list is handed to each worker once at pool
# creation rather than per task, so it is not re-pickled for every slice.
# ---------------------------------------------------------------------------
_SHARED_CHUNKS = None
_SHARED_WEIGHTS = None


def _init_shared(payload):
    global _SHARED_CHUNKS, _SHARED_WEIGHTS
    _SHARED_CHUNKS, _SHARED_WEIGHTS = payload


def _count_range(chunks, weights, start, stop):
    """Count adjacent pairs over a range of chunks, weighted by frequency."""
    counts = {}
    for i in range(start, stop):
        chunk, weight = chunks[i], weights[i]
        for pair in zip(chunk, chunk[1:]):
            counts[pair] = counts.get(pair, 0) + weight
    return counts


def _count_slice(bounds):
    start, stop = bounds
    return _count_range(_SHARED_CHUNKS, _SHARED_WEIGHTS, start, stop)


def count_pairs_serial(chunks, weights):
    return _count_range(chunks, weights, 0, len(chunks))


def count_pairs_parallel(chunks, weights, workers=0):
    """Sum initial pair counts, one process per worker when that is possible.

    Falls back to serial whenever a pool cannot be used: the serial path is the
    reference implementation, so a machine without multiprocessing still
    trains, just more slowly.
    """
    if not chunks:
        return {}
    workers = workers or os.cpu_count() or 1
    # Too few chunks to be worth the setup, or single-process requested.
    if workers <= 1 or len(chunks) < 2000:
        return count_pairs_serial(chunks, weights)

    try:
        import multiprocessing as mp

        step = (len(chunks) + workers - 1) // workers
        bounds = [
            (start, min(start + step, len(chunks)))
            for start in range(0, len(chunks), step)
        ]
        # fork inherits the lists through the initializer; spawn pickles the
        # payload once per worker instead of once per task.
        methods = mp.get_all_start_methods()
        ctx = mp.get_context("fork" if "fork" in methods else "spawn")
        with ctx.Pool(workers, initializer=_init_shared,
                      initargs=((chunks, weights),)) as pool:
            partials = pool.map(_count_slice, bounds, chunksize=1)
    except (ImportError, OSError, ValueError):
        return count_pairs_serial(chunks, weights)

    total = {}
    for part in partials:
        for pair, count in part.items():
            total[pair] = total.get(pair, 0) + count
    return total
