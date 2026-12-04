This project lets you train your own small language model, export it in pytorch format (.pt/.pth) and learn the basics of how language models work. Also, you can use it to train bigger-scale models by manually configuring if you have the hardware to do it.

## 1. Install Dependencies

Open your terminal and install the required Python libraries:

```bash
pip3 install requirements.txt
```
Or optionally do it manually
```bash
pip3 install torch inputimeout
```

`inputimeout` is optional -- it only adds the 45-second countdown to the save
prompt. Without it the trainer simply asks for a name and waits. Also it can be
overriden with --out parameter.
(NumPy is not required; it only comes in as a transitive dependency of torch.)

## 2. Add Training Data

Open `train_data.txt` and paste your training text (dialogue examples, essays,
book excerpts...). Separate entries with a blank line.

Large corpora are fine now. The trainer tokenizes to a file on disk and reads
random windows out of it, so RAM no longer grows with the size of your data
(see "Large corpora" below).

You can use your own txt file too with the new --data flag

### Training straight from a Hugging Face dataset

Instead of writing a text file, you can point the trainer at any conversation
dataset on the Hugging Face Hub:

```bash
pip install datasets        # one-time, optional

# a small everyday-dialogue subset
python3 trainer.py --hf-dataset HuggingFaceTB/smoltalk \
    --hf-config everyday-conversations --hf-max-examples 300

# a bigger one, different split
python3 trainer.py --hf-dataset HuggingFaceH4/ultrachat_200k --hf-split train_sft
```

Supported shapes, auto-detected per row:

| Dataset style | Example fields |
| --- | --- |
| OpenAI / SmolTalk / UltraChat | `messages: [{role: user/assistant, content}]` |
| ShareGPT | `conversations: [{from: human/gpt, value}]` |
| single-turn | `prompt` + `response` (or `question`/`answer`, `instruction`/`output`) |

`system`, `tool` and unknown roles are dropped rather than mislabelled, and
multi-line messages are flattened so a newline can't be mistaken for a turn
break. Everything is converted to the same `User:` / `Bot:` text format used by
`train_data.txt` -- so the loader behaves identically either way.

Flags: `--hf-config` (subset name), `--hf-split` (default `train`),
`--hf-max-examples` (stop after N conversations). `--hf-dataset` also accepts a
local `.jsonl` file with one conversation per line.

`--hf-config` is **required for datasets that bundle several subsets** --
`smoltalk` ships 14, so a bare `--hf-dataset HuggingFaceTB/smoltalk` cannot
pick one and the trainer will stop and list the valid names. Single-subset
datasets such as `HuggingFaceH4/ultrachat_200k` work without it.

Note: HF datasets are far larger than `train_data.txt`. `--hf-max-examples`
controls how much you take, and a preset that is fine for 20 exchanges will be
heavily undertrained on 300 -- use `--preset base` or `big` and a few thousand
steps.

### Pretraining on a web corpus (FineWeb-Edu, C4, ...)

Pretraining corpora are **not** conversation datasets: one row is one document,
with no instruction/response split. FineWeb-Edu's schema is

```
text, id, dump, url, date, file_path, language, language_score,
token_count, score, int_score
```

so there is no `messages`, `prompt` or `response` column for the dialogue
reader to find. Those rows are now detected and taken as plain documents:
the `text` column is used verbatim, with no `User:` / `Bot:` prefixes and with
paragraph breaks intact, because a base model should see prose as written.

```bash
pip install datasets

# the schema is detected automatically: no flag needed
python3 trainer.py --hf-dataset HuggingFaceFW/fineweb-edu \
    --hf-config sample-10BT \
    --preset modern --n-embd 1536 --n-head 12 --n-layer 16 \
    --block-size 2048 --tokenizer bpe --vocab-size 32768 \
    --batch-size 8 --steps 100000 --out base500m.pth
```

| flag | meaning |
| --- | --- |
| `--pretrain` | force the document path (use it for a local `.jsonl` dump) |
| `--text-field COLUMN` | name the text column, if it isn't `text`/`content` |
| `--min-chars N` | skip short documents (noise, nav bars, stubs) |

Detection is by declared schema only, so it costs nothing on a 1.3T-token
corpus. A dataset that carries both `messages` and `text` is treated as
conversation -- dialogue wins. `--hf-config sample-10BT` is ~10B tokens, which
is a reasonable start for a model of a few hundred million parameters; the
`default` config is ~1.3T and streams, so it never lands fully on disk.

#### Large corpora are streamed, not loaded

A web corpus does not fit in RAM, so pretraining datasets are **streamed**:
documents are read row by row and tokenized straight to the token file, and the
corpus is never held in memory. Previously the whole dataset was joined into one
string before tokenizing, which needed it twice over (the list of documents plus
the joined copy) -- sample-10BT is ~40 GB of text, so a run was OOM-killed at
180 GB RSS before it ever reached the GPU.

Two things follow from that, and both matter:

* **The vocabulary is learned from a bounded sample.** `--vocab-chars` (default
  50M) caps how much text is read to learn BPE merges. A few tens of MB already
  contains essentially every word that matters, and the full corpus is *still*
  tokenized in full -- the sample only bounds vocabulary training.
* **Token ids are unchanged.** Chunks are cut with the same rule as the
  in-memory path, and streamed output is byte-identical to
  `split_text("\\n\\n".join(documents))`. This is covered by tests that compare
  against whole-corpus encoding, so switching to streaming does not silently
  change your data.

Peak memory during tokenizing is a few chunks, not the corpus. The token cache
is keyed on the source description (`stream:<dataset> split=...`) rather than a
character count, and is reused by every later run on the same data.

```bash
# streams 10B tokens without ever loading them; look for "STREAMING DOCUMENTS"
python3 trainer.py --hf-dataset HuggingFaceFW/fineweb-edu \
    --hf-config sample-10BT --pretrain \
    --tokenizer tiktoken --vocab-chars 50000000 \
    --preset modern --n-embd 1536 --n-head 12 --n-layer 16 \
    --block-size 2048 --vocab-size 32768 --batch-size 24 --steps 70000
```

`--hf-max-examples` still applies, but for pretraining it counts *documents*,
so the useful knob there is `--min-chars` plus however many steps you run.

### Training on a corpus that is already tokenized

If someone has published the *tokens* rather than the text (for example
`anisoleai/fineweb-tokenized`, a uint16 dump of a 52,005-token BPE), there is
nothing to encode and the tokenizer step can be skipped entirely:

```bash
python3 trainer.py --tokenized-dataset anisoleai/fineweb-tokenized \
    --tokenized-max-tokens 1000000000 \
    --preset modern --n-embd 1536 --n-head 12 --n-layer 16 \
    --block-size 2048 --batch-size 24 --steps 70000
```

| Flag | Meaning |
| --- | --- |
| `--tokenized-dataset` | dataset of token ids; ids are read straight from parquet |
| `--tokenized-column` | column holding the ids (default `token_ids`) |
| `--tokenized-max-tokens` | stop after N tokens (the download bound, see below) |
| `--tokenized-max-shards` | stop after N parquet shards (~2B tokens each) |
| `--tokenized-tokenizer` | repo/path holding `tokenizer.json`, if not the data repo |
| `--tokenized-eos` | EOS id, used to place the val split (`<EOS>` is detected) |

Three things worth knowing:

* **The corpus fixes the vocabulary.** The ids are indices into the tokenizer
  that produced them, so `--vocab-size` must be left unset; passing one that
  disagrees is an error rather than a silently wrong embedding. `--tokenizer`
  is ignored on this path. The checkpoint stores `tokenizer.json` inline, so it
  reloads without hub access.
* **The dataset is multiple TB, so always pass a budget.** `--tokenized-max-tokens`
  is what bounds the *download*: shards are streamed in order and later ones are
  never fetched, so 1B tokens costs 1B tokens of network, not 8 TB.
* **Copies, then trains.** The ids are widened uint16 -> int32 into the same
  token cache the text path uses (an 8B-token budget is ~32 GB on disk), so the
  copy is disk-bound and uses no CPU. `--reuse-tokens` and the cache key work
  exactly as they do for `--hf-dataset`.

## 3. Train the Model

```bash
python3 trainer.py
```

Monitor TRAIN and VAL loss as the model learns. VAL loss is measured on the last
10% of your data, which is never trained on, if it starts rising while TRAIN
loss keeps falling, the model is overfitting. 

### Surviving a long run (backups, resume, Ctrl+C)

A long run on a big corpus will not finish in one sitting. These three flags
make it resumable:

```bash
python3 trainer.py --data corpus.txt --steps 50000 --backup-every 1000

# later, or after a crash / Ctrl+C -- keep --steps as the TOTAL budget
python3 trainer.py --data corpus.txt --steps 50000 \
    --out my_lm.pth --resume my_lm.step24000.pth

# or just let Ctrl+C save for you
python3 trainer.py --data corpus.txt --steps 50000 --save-on-interrupt
```

* `--backup-every N` writes `<out>.step<N>.pth` every N steps. The newest two
  are kept, so a crash *while* writing one cannot destroy both.
* `--resume PATH` restores the weights, the optimizer's momentum, the step
  counter, the batch order and the dropout RNG. The LR schedule therefore
  continues instead of restarting warmup.
* `--save-on-interrupt` writes a resumable checkpoint on Ctrl+C. It works
  whether the interrupt lands in the training step or in the middle of
  evaluation.

Two things worth knowing:

* **Keep `--steps` as the total, not the remainder.** The cosine schedule is a
  function of the step *and* the total, so resuming a 24-step run with
  `--steps 12` is a different (already fully decayed) schedule.
* Backups go to the same directory as `--out` and are ordinary checkpoints, so
  `python3 loader.py my_lm.step24000.pth` works on them too.

### Making evaluation cheaper

Loss is re-measured every `--eval-every` steps over both splits. On a long run
that is often the single biggest cost after the model itself:

* `--skip-train-eval` measures validation only. The train number is reported,
  never acted on, and it costs as much as val to compute.
* `--eval-iters N` lowers the samples behind each number.
* Raise `--eval-every` -- a curve sampled every 250 of 50,000 steps is mostly
  noise-free already.

## 4. Run the Model

```bash
python3 loader.py                 # tries to load the default name (model.pth)
python3 loader.py tiny.pth        # a specific checkpoint
python3 loader.py --temp 0.6 --top-k 20
python3 loader.py --prompt "User: Hi
Bot:"   # one-shot reply, then exit
```

Type `exit` (or press Ctrl+D) to end a chat. Lower `--temp` is more predictable,
higher is more creative; `--top-k 20` keeps sampling to the 20 most likely
characters.

Each reply stops at the blank line that ends a turn, so the model answers once
and waits for you instead of continuing to write the next `User:` turn. The
reliable stop signal is the blank line, not the following word.

## 5. Fine-tune into a chat model

A base model trained the way above is an autocomplete: it continues text, and
it will happily keep writing your side of the conversation. Chat behaviour is a
separate, short stage on top:

```bash
# 1. base model: as much text as you can, no structure imposed on it
python3 -m lm_weaver train --data wiki.txt --tokenizer bpe --preset base --out base.pth

# 2. chat model: conversations, in the template
python3 -m lm_weaver finetune base.pth --hf-dataset HuggingFaceTB/smoltalk --out chat.pth

# 3. talk to it
python3 -m lm_weaver chat chat.pth
```

Two stages rather than one run is deliberate. The base model should absorb as
much text as possible ("maximum knowledge, no more than an advanced
autocomplete"), while turn boundaries and "answer, then stop" are a thin layer
that would be washed out if they were taught at the same time as millions of
tokens of raw text.

### What the template does

Fine-tuning renders each conversation as:

```
<|conv_start|>
<|system|>You are terse.
<|user|>Hi
<|assistant|>Hello! How can I help?
<|conv_end|>
```

The markers are **single tokens**, not spelled-out text: `finetune` appends them
to the vocabulary after the base ids (`423 -> 430` in the small example above),
so every existing id keeps its meaning and the pretrained embedding rows stay
valid. Only the new rows start random.

The old `User:` / `Bot:` format is ambiguous: a user can type "Bot:", and the
model cannot tell a real turn boundary from text. Angle-bracket markers cannot
be produced from ordinary input, and generation stops on their ids directly.

### Flags that matter

| flag | meaning |
|------|---------|
| `--steps` | how long to train; 1500 covers a few thousand conversations |
| `--lr` | default `3e-4`, deliberately lower than pretraining |
| `--vocab-size N` | learn a *new* BPE vocabulary from the chat data |
| `--keep-vocab` | reuse the base vocabulary exactly (default) |
| `--system-prompt` | prepend one system message to every conversation |
| `--reasoning` | train on reasoning traces (see below) |
| `--val-fraction` | held-out tail, default `0.02` |

`--vocab-size` is worth considering when the base model was trained on very
different text: the merge list is rebuilt from the data the chat model actually
sees. With no flag the base vocabulary is reused, which is what keeps the two
stages' ids aligned.

### Reasoning models

Datasets that show their working — GSM8K-style `####` answers, `<<reasoning>>`
or `Reasoning:` prefixes, or this package's own `<|think|>` blocks — can be
trained with `--reasoning`. The trace is split out of the assistant's turn and
rendered as a block that precedes the answer:

```
<|user|>What is 2+2?
<|think|>2 plus 2 equals 4<|/think|>
<|assistant|>4
```

At inference the model is then prompted *into* a think block, generates its
working, closes it, and writes the answer. Chat output shows the two parts
separately:

```
You: What is 2+2?
  [thinking] 2 plus 2 equals 4
Bot: 4
```

Prompting a reasoning model straight at the answer instead asks it to continue
from a state it never saw in training; on a small checkpoint that produced
scrambled text (`2` then `plus 5 is 8`) while the same model given the think
marker reproduced its trace exactly. That is why the marker is part of the
prompt, not a formatting detail.

If `--reasoning` is given but no trace is found, fine-tuning says so and trains
as ordinary chat rather than silently producing an empty template.

## Choosing the model size

Everything about the network's shape lives in `ModelConfig` in
`src/lm_weaver/model.py`. You can pick a preset or override any single value
from the command line:

```bash
python3 trainer.py --list-presets        # print sizes with your vocabulary
python3 trainer.py --preset tiny         # 107k params, trains faster
python3 trainer.py --preset big          # 4.8M params
python3 trainer.py --n-layer 8 --steps 20000
python3 trainer.py --data my.txt --out run1.pth
```

| preset | parameters | n_embd | n_head | n_layer | block_size |
|--------|-----------:|-------:|-------:|--------:|-----------:|
| tiny   |    107,436 |     64 |      4 |       2 |         32 |
| small  |    349,484 |     96 |      4 |       3 |         64 |
| base   |    811,308 |    128 |      4 |       4 |         64 |
| big    |  4,789,804 |    256 |      8 |       6 |        128 |
| modern | 25,253,376 |    512 |      8 |       8 |        512 |

### The modern architecture

`modern` turns on four opt-in switches that are each off by default:

| flag | what it does |
|------|--------------|
| `--pos-emb rope` | RoPE instead of a learned position table; costs zero parameters and removes the hard `block_size` cap on learned positions |
| `--fused-attention` | one QKV matmul + `scaled_dot_product_attention` (Flash-Attention when available) instead of `n_head` separate heads plus a `cat` |
| `--mlp swiglu` | Llama-style gated MLP: `silu(xW1) * xW3` then `W2` |
| `--qk-norm` | RMSNorm on q and k before attention; stabilises deep models (needs `--fused-attention`) |

```bash
python3 trainer.py --preset modern --steps 40000 --batch-size 64 \
                   --no-bias --lr 6e-4 --warmup 1000
```

**All four default to the old behaviour**, so checkpoints trained before they
existed (`example.pth`, `Model.pth`) still load and produce byte-identical
output. They are only active when you ask for them, which also means a
`--pos-emb rope` model cannot be resumed from an old checkpoint.

### The tokenizer

`--tokenizer bpe` learns a **byte-level BPE** vocabulary instead of one id per
character. This is the single biggest lever on how much text fits in a fixed
context, and it is required for anything above ~50M parameters:

```bash
python3 trainer.py --tokenizer bpe --vocab-size 32768 \
                   --pos-emb rope --fused-attention --mlp swiglu --qk-norm \
                   --steps 40000 --batch-size 64 --no-bias --lr 6e-4
```

| vocab | chars/token | text in a 2048-token context |
|------:|------------:|-----------------------------:|
| 44 (char) | 1.0 | ~2 KB |
| 2,048 | ~2.2 | ~4.4 KB |
| 32,768 | ~2.8 | ~5.7 KB |

Measured on 3 MB of source-code-like text on an Apple M4. Technical prose with long
identifiers compresses less than English chatbots do; for ordinary chat text
expect closer to 3.5-4 chars/token, i.e. ~8 KB in a 2048-token block.

Trade-off to keep in mind: embeddings and the output head cost `2 x vocab x
n_embd`. At `n_embd=1024` and vocab=32768 that is **67M parameters spent on
the vocabulary alone**, which is why larger-vocabulary models usually run
narrower (e.g. `--n-embd 768 --n-layer 16`) or leave `--tie-embeddings` on.

Byte-level BPE can encode *any* input -- there is no unknown-character path,
so `unknown_chars()` is always empty and Unicode/emoji round-trip exactly.
The one caveat: a model that is still learning can emit the individual bytes
of a multi-byte character, which shows up as a replacement character in chat.

#### Faster encoding on large corpora

`--tokenizer tiktoken` learns **exactly the same vocabulary** but encodes it
with [tiktoken](https://github.com/openai/tiktoken)'s Rust core, which is about
**17x faster** (measured 1.8 -> 30 MB/s on a 4.5 MB corpus). It needs the
optional package (`pip install tiktoken`) and changes nothing about the model:

```bash
python3 trainer.py --data fineweb.txt --tokenizer tiktoken --vocab-size 32768 ...
```

The two are interchangeable, and that is enforced rather than assumed:

- The ids are **byte-identical** to `--tokenizer bpe`. The test suite asserts
  this on adversarial input -- leading/trailing whitespace, whitespace runs,
  unicode, empty strings, chat markers and code.
- A checkpoint stores the same `"type": "bpe"` payload either way, so a file
  trained with `tiktoken` loads on a machine that has never installed it (just
  slower). `--tokenizer` is a *speed* switch, never a correctness switch.
- Loading any BPE checkpoint uses the fast encoder when tiktoken is available,
  so existing models get the speedup without retraining.

This matters only when encoding dominates: for a 40 GB corpus it is roughly
6 hours versus 22 minutes. On a few MB the difference is seconds, and plain
`bpe` keeps the dependency count at zero.

Training the vocabulary happens once, at the start of training. Work scales
with the number of distinct words rather than corpus length. Measured on an 
Apple M4: 3 MB of text takes **~2 s** for vocab=3000 and **~24 s** for 
vocab=8000 on a 36 MB corpus. Very small corpora stop early -- a merge is only
kept if the pair occurs twice.

**Vocabulary training is serial, and parallelising it does not help.** It was
tried two ways, both measured, and both reverted or left off by default:

| corpus | vocab | original | priority queue | 8 processes |
|--------|-------|----------|----------------|-------------|
| 3.0 MB | 3000 | 1.9 s | 2.6 s | 1.9–2.0 s |
| 36 MB | 8000 | 23.5 s | — | 23.1 s |

The merge loop is inherently sequential: merge N+1 depends on every chunk that
merge N rewrote. Only the initial pair count can be split across cores, and it
is a small share of the total. So the lever for slow vocabulary training is a
smaller `--vocab-size` or less text, not more cores. `bpe_train.py` still
offers the parallel count (it is correct and free when unused), and the merges
are identical for any worker count -- both are covered by tests.

Splitting text into chunks is done with a regex rather than a per-character
loop, which is 5x faster on the split step. It is checked against the original
loop on 200+ randomised whitespace cases, because the merge list is saved in
every checkpoint and must not shift.

Old checkpoints keep working. `save_checkpoint` writes format 3 with an
explicit tokenizer type, and both formats 1 and 2 (character-only, with a
`chars_mapping` key) still load through `tokenizer_from_checkpoint`.

Rules of thumb:

- **Wider/deeper needs more data.** On a small corpus, `big` will overfit:
  VAL loss bottoms out early and climbs. Watch it and prefer a smaller preset.
- **`n_embd` must be divisible by `n_head`.** The trainer says so clearly if not.
- **`block_size`** is how many characters of context the model sees. Longer
  context needs more data to pay off.
- Each extra layer at `base` width costs about 197k parameters.

Run `PYTHONPATH=src python3 -m lm_weaver.test_model` to check the model still
behaves (shapes, causality, checkpoint round-trip, turn-boundary stopping,
Hugging Face conversion). It needs no extra libraries.

## Large corpora

Tokenizing used to happen in RAM and the corpus was copied several times on the
way, so a big dataset ran out of memory before training began. That is fixed.
The pipeline is now:

1. read the text once,
2. split it into ~1 MB chunks at newline boundaries,
3. tokenize the chunks in parallel, one process per core,
4. append the ids to an int32 file and memory-map it,
5. draw each batch as a random window from that file.

Nothing bigger than a few chunks is ever resident, so **memory no longer scales
with corpus size**. Measured on an Apple M4 (peak resident memory during tokenizing):

| corpus | tokens | time | peak RSS |
|-------:|-------:|-----:|---------:|
| 7.5 MB | 1.14 M | 5.0 s | 305 MB |
| 68 MB | 10.3 M | 31 s | 680 MB |

The growth you see is the raw text itself (it is read as a string before
chunking), not the tokens.

#### Two knobs, because tiktoken has two kinds of parallelism

`--tokenizer tiktoken` uses tiktoken's `encode_batch`, which spreads a batch of
strings across **threads** inside one call, and `--tokenize-workers` runs
several **processes**, each with its own GIL. Total parallelism is roughly
`workers x --tokenize-threads`, and the split matters more than the product.
Measured on a 10-core machine, tokenizing a 20 MB corpus:

| workers | threads | total | throughput |
|---|---|---|---|
| 1 | 10 | 10 | 65 MB/s |
| 8 | 1 | 8 | 78 MB/s |
| 4 | 2 | 8 | 106 MB/s |
| 8 | 2 | 16 | 95 MB/s |
| 4 | 4 | 16 | **113 MB/s** |

Two things to take from this. First, **processes beat threads at equal
parallelism** (4x2 = 106 vs 8x1 = 78): threads share one GIL, processes do not.
Second, more total parallelism helps a little past the core count but the curve
is very flat, so the winning region is a handful of processes with a couple of
threads each rather than either extreme.

One problem this fixes: tiktoken defaults to **8 threads per call regardless of
the machine**. On an AMD EPYC it silently caps each call at 8 threads and all the
compute of that cpu gets wasted, so `--tokenize-threads` is worth setting explicitly.
Defaults now derive it as `cores / workers`.

`CHUNK_CHARS` is 100k rather than 1 MB for the same reason: `encode_batch`
parallelises across the strings in one call, and 100k-character strings measured
97 MB/s against 51 MB/s for one big string.

There is no fixed answer that is optimal on every CPU, so measure it:

```bash
# 20 MB or so is enough to get a stable number
for w in 2 4 8; do
  for t in 1 2 4; do
    python3 trainer.py --data sample.txt --tokenizer tiktoken \
      --tokenize-workers $w --tokenize-threads $t \
      --token-cache /tmp/t.bin --steps 1 2>&1 | grep -oE '[0-9.]+ MB/s'
    rm -f /tmp/t.bin
  done
done
```

```bash
# keep the token file somewhere with room (it is 4 bytes per token)
python3 trainer.py --data big.txt --token-cache /scratch/tokens.bin
```

#### Tokenize once, train many times

Tokenizing is a **one-time** cost, not a per-run one. Training never re-encodes
anything: the token file *is* the corpus from then on, and steps are random
windows read through a memory map. So the workflow for a long run is

```bash
# 1. tokenize once (this is the expensive part)
python3 trainer.py --data big.txt --tokenizer tiktoken --tokenize-workers 8 \
    --token-cache /scratch/tokens.bin --steps 1     # tiny run just to build it

# 2. every later run reuses it instantly -- look for "REUSING TOKEN CACHE"
python3 trainer.py --data big.txt --tokenizer tiktoken \
    --token-cache /scratch/tokens.bin --steps 70000
```

`--steps 1` builds the cache without wasting GPU time; the second run starts
training immediately. The file is 4 bytes per token (10B tokens = 40 GB), so
point `--token-cache` at a disk with room. It is invalidated automatically when
the corpus length or the vocabulary changes; `--reuse-tokens` forces reuse
anyway (only if you are sure). For `--hf-dataset` runs the cache key is the
source description instead of a length, since a streamed corpus has no known
size.

Idle RAM that is not needed stays free for the OS page cache, so the file is
read from memory after the first pass -- no per-step disk cost.

Idle RAM that is not needed stays free for the OS page cache, so the file is
read from memory after the first pass -- no per-step disk cost.

### --shuffle-repeats is gone

`--shuffle-repeats` used to concatenate N reshuffled copies of the whole corpus
in memory before tokenizing. With the old default of 120, a 4 GB dataset became
a **480 GB string** -- the actual cause of the OOM. Shuffling now happens at
batch level, so repeating adds no memory at all. Use `--data-repeats N` to see
each token N times per epoch; the old flag still works but is deprecated and
maps onto the new one.

## Using an older model

Checkpoints from before format 2 are no longer supported -- they stored no
architecture information, so the loader could not rebuild the network. Retrain
with the current `trainer.py`; the bundled `example.pth` shows the current
format.

## Project Files

```
trainer.py            thin wrapper: python3 trainer.py  -> src/lm_weaver/trainer.py
loader.py             thin wrapper: python3 loader.py   -> src/lm_weaver/loader.py
train_data.txt        the dataset you place text in
example.pth           a small model trained from train_data.txt
src/lm_weaver/
  __init__.py         package exports
  __main__.py         python3 -m lm_weaver train|finetune|chat
  model.py            network, ModelConfig, tokenizer, checkpoint format
  trainer.py          trains a base model and saves a .pth
  finetune.py         turns a base model into a chat/reasoning model
  chat_format.py      the chat template and reasoning-trace splitting
  loader.py           loads a .pth so you can test or chat with it
  hf_data.py          converts Hugging Face datasets into training text
  bpe_train.py        parallel pair counting for BPE vocabulary training
  token_store.py      memory-mapped token files (keeps RAM flat)
  parallel_encode.py  splits and encodes a corpus across processes
  test_model.py       tests for the model, template and dataset conversion
```

`src/lm_weaver/model.py` is the single source of truth for the network, so a
model trained by `trainer.py` always loads in `loader.py`.

The two root wrappers only forward to the package, which keeps
`python3 trainer.py` working from a fresh clone with no install step. If you
prefer the packaged entry points:

```bash
pip install -e .                 # or: pip install -e '.[hf]'
lm-weaver train --preset small
lm-weaver chat example.pth
python3 -m lm_weaver train       # same thing, no install (needs PYTHONPATH=src)
```

Run the tests from the repo root:

```bash
PYTHONPATH=src python3 -m lm_weaver.test_model
# or, after pip install -e . :
python3 -m pytest
```

Checkpoints store their architecture and sampling settings next to the weights,
so changing defaults in `trainer.py` never breaks an existing model.

## What each checkpoint contains

| key | meaning |
|-----|---------|
| `format` | checkpoint format version (3) |
| `config` | architecture: vocab, block_size, n_embd, n_head, n_layer... |
| `tokenizer` | tokenizer spec: `char`, `bpe`, or `chat` (base vocab + markers) |
| `chars_mapping` | characters, kept for character models and older loaders |
| `model_state_dict` | the trained weights |
| `app_config` | sampling settings (temperature, top_k) saved by the trainer |
| `final_train_loss`, `final_val_loss`, `best_val_loss` | training results |
| `chat_format` | present on chat models: template version |
| `reasoning` | present on chat models: whether `<|think|>` traces were trained |
| `base_checkpoint` | the base model this chat model was fine-tuned from |
| `step` | present on backups/interrupt saves: last completed step (`--resume` continues at `step + 1`) |
| `optimizer_state` | present on backups/interrupt saves: AdamW moments, so a resume keeps its momentum |
| `torch_rng_state`, `generator_state` | present on backups: dropout and batch-order RNG, so a resume is bit-identical to an uninterrupted run |

A chat checkpoint's `tokenizer` is `{"type": "chat", "base_vocab": N,
"reasoning": bool, "inner": {...}}`. `inner` is the base tokenizer, so the chat
model still decodes ordinary text exactly as the base model did; ids `N..N+6`
are the markers.

These scripts train small models. While the model can learn basic grammar and
sentence structure, it lacks reasoning abilities and cannot perform math.
