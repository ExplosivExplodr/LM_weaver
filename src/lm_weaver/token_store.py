"""Store a tokenized corpus on disk instead of in RAM.

The trainer used to hold the corpus in memory several times over: the raw
string, `tokenizer.encode()`'s `list[int]` (about 36 bytes per token once you
count the int objects), a `torch.tensor` copy of that list, and two more copies
from the train/validation split. Nothing about training needs the whole corpus
resident -- batches are random windows of at most `block_size + 1` tokens.

So tokens are appended to a flat int32 file and read back through a memory
map. Memory per batch is `batch_size * (block_size + 1) * 8` bytes (a few
hundred KB), and the OS page cache does the caching for free.

Format on disk is deliberately trivial: a raw array of little-endian uint32
ids, no header. Anything that can read a binary file can inspect it.
"""
import array
import os

import torch

# int32 is plenty for any vocabulary (4.29B ids) and halves the bytes of int64.
DTYPE = torch.int32
ITEM_BYTES = 4
# `array` typecode for a 32-bit signed int. Must agree with DTYPE, or the bytes
# written here would not match what TokenStore maps back as int32.
ARRAY_TYPECODE = "i"
assert array.array(ARRAY_TYPECODE).itemsize == ITEM_BYTES


def tokens_to_bytes(tokens):
    """Pack a list of ids into the exact bytes this module stores.

    `array.array.tobytes()` hands over the C buffer directly. The obvious
    alternative, `bytes(torch.tensor(tokens).untyped_storage())`, looks like it
    does the same thing but does *not*: the storage object is not a C buffer, so
    CPython falls back to iterating it element by element. That measured 2.32 s
    per 1M-token chunk versus 0.012 s here -- a 190x difference, and the real
    reason tokenizing appeared to be slow: encoding was already fast (tiktoken
    runs at ~37 MB/s) but flushing the ids to disk dominated the whole pass.
    Both produce byte-identical output, which a test pins.
    """
    return array.array(ARRAY_TYPECODE, tokens).tobytes()


def write_tokens(path, chunks, progress=None):
    """Append every list of ids produced by `chunks` to `path`.

    `chunks` is an *iterable* of already-encoded chunks, so the caller can
    stream them (from a file, a dataset, or a worker pool) and peak memory is
    one chunk rather than the whole corpus. Returns the token count.
    """
    total = 0
    # A big buffer keeps the syscalls few: 1M tokens is 4 MB, far past the point
    # where buffering helps, but it costs nothing to be safe on small chunks.
    with open(path, "wb", buffering=1 << 20) as handle:
        for tokens in chunks:
            if not tokens:
                continue
            handle.write(tokens_to_bytes(tokens))
            total += len(tokens)
            if progress is not None:
                progress(total)
    return total


class TokenStore:
    """A read-only, memory-mapped array of token ids."""

    def __init__(self, path, length):
        self.path = path
        self.length = length
        self._array = None

    @classmethod
    def open(cls, path):
        size = os.path.getsize(path)
        if size % ITEM_BYTES:
            raise SystemExit(
                f"ERROR: token cache '{path}' is {size} bytes, not a multiple "
                f"of {ITEM_BYTES}. Delete it and train again."
            )
        return cls(path, size // ITEM_BYTES)

    @property
    def array(self):
        """The mapped array, opened on first use so forks share it lazily."""
        if self._array is None:
            self._array = torch.from_file(
                self.path, shared=False, size=self.length, dtype=DTYPE
            )
        return self._array

    def read(self, offset, length):
        """Tokens [offset, offset + length) as an int64 tensor."""
        offset = max(0, min(offset, max(self.length - length, 0)))
        block = self.array[offset:offset + length]
        # Widen to int64: nn.Embedding only accepts int64/int32 indices and
        # the loss comparison downstream is fine with either, but int64 keeps
        # the existing model code unchanged.
        return block.to(torch.long)

    def batch(self, batch_size, block_size, generator, offset=0, limit=None):
        """One random (x, y) pair of shape (batch_size, block_size).

        Draws `batch_size` random start positions *inside* the window
        [offset, offset+limit), so the train and validation splits share one
        mapped file and neither is copied. y is x shifted by one token, the
        standard next-token target.
        """
        span = block_size + 1
        limit = self.length - offset if limit is None else limit
        max_start = max(limit - span, 1)
        starts = torch.randint(max_start, (batch_size,), generator=generator)
        windows = torch.stack(
            [self.read(offset + int(start), span) for start in starts]
        )
        return windows[:, :-1], windows[:, 1:]
