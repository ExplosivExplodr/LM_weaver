This project lets you train your own small language model, export it in pytorch format (.pt/.pth) and learn the basics of how language models work.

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
prompt. Without it the trainer simply asks for a name and waits.
(NumPy is not required; it only comes in as a transitive dependency of torch.)

## 2. Add Training Data

Open `train_data.txt` and paste your training text (dialogue examples, essays,
book excerpts...). Separate entries with a blank line. Avoid excessively large
datasets (e.g. 70 MB or more).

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

## 3. Train the Model

```bash
python3 trainer.py
```

Monitor TRAIN and VAL loss as the model learns. VAL loss is measured on the last
10% of your data, which is never trained on, if it starts rising while TRAIN
loss keeps falling, the model is overfitting. 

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

Measured on 3 MB of source-code-like text on an M4. Technical prose with long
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

Training the vocabulary happens once, at the start of training. Work scales
with the number of distinct words rather than corpus length, and words keep
their leading space (`" the"`, not `"the"`) the way GPT-2 and Qwen do. Measured
on an M4: 3 MB of text takes **182 s** for vocab=32768, and seconds for 2048.
Very small corpora stop early -- a merge is only kept if the pair occurs twice.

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
  __main__.py         python3 -m lm_weaver train|chat
  model.py            network, ModelConfig, tokenizer, checkpoint format
  trainer.py          trains a model and saves a .pth
  loader.py           loads a .pth so you can test or chat with it
  hf_data.py          converts Hugging Face datasets into training text
  test_model.py       tests for the model and dataset conversion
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
| `format` | checkpoint format version (2) |
| `config` | architecture: vocab, block_size, n_embd, n_head, n_layer... |
| `chars_mapping` | characters, so the model can encode/decode its own text |
| `model_state_dict` | the trained weights |
| `app_config` | sampling settings (temperature, top_k) saved by the trainer |
| `final_train_loss`, `final_val_loss`, `best_val_loss` | training results |

These scripts train small models. While the model can learn basic grammar and
sentence structure, it lacks reasoning abilities and cannot perform math.
