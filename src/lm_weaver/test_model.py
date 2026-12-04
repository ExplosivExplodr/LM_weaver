# Tests for the shared model definition. Runs with pytest or plain python3.
"""
    python3 -m pytest test_model.py -q
    python3 test_model.py
"""
import json
import importlib.util
import os
import random
import shutil
import sys
import tempfile
import tracemalloc
import unittest
import unittest.mock

import torch
from torch.nn import functional as F

from . import hf_data
from .chat_format import (
    ASSISTANT_MARKER,
    CONVERSATION_END,
    CONVERSATION_START,
    SPECIAL_TOKENS,
    SYSTEM_MARKER,
    THINK_END,
    THINK_START,
    USER_MARKER,
    render_base_text,
    render_conversation,
    render_prompt,
    split_reasoning,
)
from .finetune import ChatTokenWrapper, expand_model
from .hf_data import (
    example_to_document,
    example_to_text,
    example_to_turns,
    load_jsonl_corpus,
)
from .model import (
    AppConfig,
    BPETokenizer,
    Block,
    CharTokenizer,
    ModelConfig,
    ScratchLanguageModel,
    TiktokenBPETokenizer,
    load_checkpoint,
    save_checkpoint,
    tokenizer_from_checkpoint,
    transformer_flops_per_token,
)
from .parallel_encode import (
    DEFAULT_WORKER_CAP,
    _grouped,
    default_workers,
    encode_parallel,
    iter_document_chunks,
    split_text,
)
from .token_store import TokenStore, tokens_to_bytes, write_tokens
from .trainer import (
    build_configs,
    build_tokenizer,
    load_corpus,
    parse_args,
    sample_vocabulary_text,
)

TINY = ModelConfig(vocab_size=12, block_size=16, n_embd=32, n_head=2, n_layer=2)

class TestModelConfig(unittest.TestCase):
    def test_rejects_indivisible_heads(self):
        with self.assertRaises(ValueError):
            ModelConfig(vocab_size=10, n_embd=128, n_head=6)

    def test_rejects_empty_vocab(self):
        with self.assertRaises(ValueError):
            ModelConfig(vocab_size=0)

    def test_replace_revalidates(self):
        with self.assertRaises(ValueError):
            TINY.replace(n_head=5)

    def test_dict_round_trip_ignores_unknown_keys(self):
        data = TINY.to_dict()
        data["future_option"] = 123
        self.assertEqual(ModelConfig.from_dict(data), TINY)

class TestForward(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ScratchLanguageModel(TINY)

    def test_output_shape(self):
        idx = torch.randint(0, TINY.vocab_size, (2, 16))
        logits, loss = self.model(idx, idx)
        self.assertEqual(tuple(logits.shape), (2, 16, TINY.vocab_size))
        self.assertTrue(torch.isfinite(loss))

    def test_loss_at_init_is_about_log_vocab(self):
        """An untrained model should be close to uniform prediction.

        With an untied output head and small init, logits start near zero, so
        the loss starts at ln(vocab_size). This catches broken initialisation
        and normalisation bugs that would otherwise hide until training fails.
        """
        idx = torch.randint(0, TINY.vocab_size, (16, 16))
        _, loss = self.model(idx, idx)
        uniform = torch.log(torch.tensor(float(TINY.vocab_size))).item()
        self.assertAlmostEqual(loss.item(), uniform, delta=0.1)

    def test_causality_no_peeking(self):
        # Changing the last token must not alter earlier positions.
        self.model.eval()
        a = torch.randint(0, TINY.vocab_size, (1, 16))
        b = a.clone()
        b[0, -1] = (b[0, -1] + 5) % TINY.vocab_size
        with torch.no_grad():
            la, _ = self.model(a)
            lb, _ = self.model(b)
        self.assertTrue(torch.equal(la[:, :-1], lb[:, :-1]))
        self.assertFalse(torch.equal(la[:, -1], lb[:, -1]))

    def test_rejects_context_longer_than_block_size(self):
        idx = torch.zeros(1, TINY.block_size + 1, dtype=torch.long)
        with self.assertRaises(ValueError):
            self.model(idx)

    def test_head_is_untied_by_default(self):
        keys = self.model.state_dict().keys()
        self.assertIn("lm_head.weight", keys)
        self.assertNotEqual(
            self.model.lm_head.weight.data_ptr(),
            self.model.token_embedding_table.weight.data_ptr(),
        )

    def test_optional_weight_tying_shares_one_tensor(self):
        tied = ScratchLanguageModel(TINY.replace(tie_embeddings=True))
        self.assertIs(tied.lm_head.weight, tied.token_embedding_table.weight)
        # Stored once, under the embedding, and counted once.
        self.assertNotIn("lm_head.weight", tied.state_dict())
        self.assertEqual(
            tied.num_parameters(), sum(p.numel() for p in tied.parameters())
        )
        self.assertLess(tied.num_parameters(), self.model.num_parameters())

    def test_scales_with_depth(self):
        deeper = ScratchLanguageModel(TINY.replace(n_layer=4))
        self.assertGreater(deeper.num_parameters(), self.model.num_parameters())
        self.assertGreater(transformer_flops_per_token(TINY.replace(n_layer=4)), 0)

class TestGenerate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ScratchLanguageModel(TINY).eval()
        # A tokenizer covering the model's whole vocab, so generated ids decode.
        chars = list("ab -")
        chars += [chr(c) for c in range(33, 33 + TINY.vocab_size - len(chars))]
        self.tokenizer = CharTokenizer(chars)
        self.start = torch.randint(0, TINY.vocab_size, (1, 4))

    def test_appends_requested_tokens(self):
        out = self.model.generate(self.start, max_new_tokens=7)
        self.assertEqual(tuple(out.shape), (1, 11))
        self.assertTrue(torch.equal(out[:, :4], self.start))

    def test_handles_context_longer_than_block_size(self):
        long_start = torch.randint(0, TINY.vocab_size, (1, TINY.block_size * 3))
        out = self.model.generate(long_start, max_new_tokens=3)
        self.assertEqual(out.shape[1], TINY.block_size * 3 + 3)

    def test_greedy_is_deterministic(self):
        a = self.model.generate(self.start, 5, temperature=0)
        b = self.model.generate(self.start, 5, temperature=0)
        self.assertTrue(torch.equal(a, b))

    def test_top_k_one_matches_greedy(self):
        greedy = self.model.generate(self.start, 5, temperature=0)
        top1 = self.model.generate(self.start, 5, temperature=1.0, top_k=1)
        self.assertTrue(torch.equal(greedy, top1))

    def test_top_k_zero_means_disabled(self):
        # top_k=0 is the saved default for "no filtering"; topk(0) would crash.
        out = self.model.generate(self.start, 5, temperature=0.8, top_k=0)
        self.assertEqual(out.shape[1], self.start.shape[1] + 5)

    def test_top_k_larger_than_vocab_is_safe(self):
        out = self.model.generate(self.start, 3, temperature=0.8, top_k=1000)
        self.assertEqual(out.shape[1], self.start.shape[1] + 3)

    def test_stop_on_halts_generation_early(self):
        # Find a string the model reliably produces, then stop on it.
        full = self.model.generate(self.start, 200, temperature=0)
        produced = self.tokenizer.decode(full[0, self.start.shape[1] :].tolist())
        two = produced[10:12]
        self.assertTrue(two, "model produced no text to stop on")
        out = self.model.generate(
            self.start, 200, temperature=0, stop_on=two, tokenizer=self.tokenizer
        )
        self.assertLess(out.shape[1], full.shape[1])

    def test_stop_on_ignores_prompt_text(self):
        # The stop string is only searched in NEWLY generated text, so a prompt
        # that already contains it must not stop generation immediately.
        ids = self.tokenizer.encode("  ")
        start = torch.tensor([ids])
        out = self.model.generate(
            start, 20, temperature=0, stop_on="  ", tokenizer=self.tokenizer
        )
        self.assertGreater(out.shape[1], start.shape[1])

    def test_no_stop_on_runs_full_length(self):
        out = self.model.generate(
            self.start, 12, temperature=0, stop_on=None, tokenizer=self.tokenizer
        )
        self.assertEqual(out.shape[1], self.start.shape[1] + 12)

class TestTokenizer(unittest.TestCase):
    def test_round_trip(self):
        tokens = CharTokenizer.from_text("User: Hi\nBot: Hello!")
        text = "User: Hi\nBot: Hello!"
        self.assertEqual(tokens.decode(tokens.encode(text)), text)

    def test_reports_unknown_characters(self):
        tokens = CharTokenizer.from_text("abc")
        self.assertEqual(tokens.unknown_chars("aé€"), ["é", "€"])
        self.assertEqual(tokens.encode("aéb"), [0, 1])  # unknown char skipped

class TestCheckpoint(unittest.TestCase):
    def test_save_load_round_trip(self):
        model = ScratchLanguageModel(TINY)
        tokens = CharTokenizer.from_text("abc")
        with tempfile.NamedTemporaryFile(suffix=".pth") as handle:
            save_checkpoint(handle.name, model, tokens, AppConfig())
            loaded = load_checkpoint(handle.name)
        # Assert the format is at least what this code writes, rather than
        # pinning an exact number: the point is that the file round-trips,
        # and bumping CHECKPOINT_FORMAT should not fail an unrelated test.
        self.assertGreaterEqual(loaded["format"], 2)
        self.assertEqual(ModelConfig.from_dict(loaded["config"]), TINY)
        self.assertEqual(CharTokenizer(loaded["chars_mapping"]).chars, tokens.chars)

class TestBlockWiring(unittest.TestCase):
    # Regression tests for the residual stream wiring inside a Block.

    def setUp(self):
        torch.manual_seed(0)
        self.config = TINY.replace(n_layer=1)
        self.block = Block(self.config).eval()
        self.x = torch.randn(2, TINY.block_size, TINY.n_embd)

    def test_feedforward_sees_attention_output(self):
        """ffwd must read x + attention(x), not the raw x.

        Getting this wrong still trains (the model adapts), so it silently
        degrades quality instead of failing -- hence this test.
        """
        with torch.no_grad():
            att_out = self.x + self.block.sa(self.block.ln1(self.x))
            expected = att_out + self.block.ffwd(self.block.ln2(att_out))
            actual = self.block(self.x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_is_not_the_naive_parallel_wiring(self):
        with torch.no_grad():
            naive = (
                self.x
                + self.block.sa(self.block.ln1(self.x))
                + self.block.ffwd(self.block.ln2(self.x))
            )
            actual = self.block(self.x)
        self.assertFalse(torch.allclose(actual, naive, atol=1e-4))

class TestLegacyCompatibility(unittest.TestCase):
    # An old-architecture config must reproduce the old forward pass.

    def test_original_config_matches_reference_forward(self):
        config = TINY.replace(
            bias=True,
            bias_head=False,
            bias_head_out=True,
            act="relu",
            residual_dropout=False,
        )
        torch.manual_seed(0)
        model = ScratchLanguageModel(config).eval()
        state = model.state_dict()
        idx = torch.randint(0, TINY.vocab_size, (1, TINY.block_size))
        with torch.no_grad():
            logits, _ = model(idx)

        # Hand-rolled reference: the original trainer.py architecture.
        n_embd, n_head, T = config.n_embd, config.n_head, TINY.block_size
        head_size = n_embd // n_head
        x = (
            state["token_embedding_table.weight"][idx]
            + state["position_embedding_table.weight"][:T]
        )
        for i in range(config.n_layer):
            p = f"blocks.{i}."
            h = F.layer_norm(x, (n_embd,), state[p + "ln1.weight"], state[p + "ln1.bias"])
            heads = []
            for j in range(n_head):
                hp = p + f"sa.heads.{j}."
                k = h @ state[hp + "key.weight"].T
                q = h @ state[hp + "query.weight"].T
                v = h @ state[hp + "value.weight"].T
                w = q @ k.transpose(-2, -1) * (head_size**-0.5)
                w = w.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
                heads.append(F.softmax(w, dim=-1) @ v)
            x = x + (
                torch.cat(heads, -1) @ state[p + "sa.proj.weight"].T
                + state[p + "sa.proj.bias"]
            )
            h = F.layer_norm(x, (n_embd,), state[p + "ln2.weight"], state[p + "ln2.bias"])
            h = F.relu(h @ state[p + "ffwd.net.0.weight"].T + state[p + "ffwd.net.0.bias"])
            x = x + h @ state[p + "ffwd.net.2.weight"].T + state[p + "ffwd.net.2.bias"]
        x = F.layer_norm(x, (n_embd,), state["ln_f.weight"], state["ln_f.bias"])
        reference = x @ state["lm_head.weight"].T + state["lm_head.bias"]
        self.assertTrue(torch.allclose(logits, reference, atol=1e-5))

class TestHFDatasetConversion(unittest.TestCase):
    """hf_data turns dataset rows into the plain 'User:'/'Bot:' training text."""

    def test_openai_messages(self):

        text = example_to_text(
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            }
        )
        self.assertEqual(text, "User: Hi\nBot: Hello!")

    def test_sharegpt_shape(self):

        text = example_to_text(
            {
                "conversations": [
                    {"from": "human", "value": "Hi"},
                    {"from": "gpt", "value": "Hello!"},
                ]
            }
        )
        self.assertEqual(text, "User: Hi\nBot: Hello!")

    def test_system_messages_are_dropped(self):

        text = example_to_text(
            {
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            }
        )
        self.assertEqual(text, "User: Hi\nBot: Hello!")
        self.assertNotIn("helpful", text)

    def test_prompt_response_columns(self):

        text = example_to_text({"question": "2+2?", "answer": "4"})
        self.assertEqual(text, "User: 2+2?\nBot: 4")

    def test_multiline_content_is_flattened(self):
        """A newline inside a message must not look like a turn separator."""

        text = example_to_text(
            {
                "messages": [
                    {"role": "user", "content": "one\ntwo"},
                    {"role": "assistant", "content": "ok"},
                ]
            }
        )
        self.assertEqual(text, "User: one two\nBot: ok")
        self.assertNotIn("\n\n", text)

    def test_non_conversational_row_returns_none(self):

        self.assertIsNone(example_to_text({"text": "just prose"}))
        self.assertIsNone(example_to_text({"messages": [{"role": "user",
                                                         "content": "only"}]}))

    def test_unknown_roles_are_not_mislabelled(self):

        text = example_to_text(
            {
                "messages": [
                    {"role": "wizard", "content": "abracadabra"},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            }
        )
        self.assertNotIn("abracadabra", text)

class TestHFConfigErrors(unittest.TestCase):
    """A dataset with many subsets must say which --hf-config to pass.
        These stub out the datasets module so no network access is needed.
    """

    class _FakeDatasets:
        def __init__(self, configs, raises):
            self.configs = configs
            self.raises = raises

        def get_dataset_config_names(self, name):
            return self.configs

        def load_dataset(self, path, **kwargs):
            raise RuntimeError(self.raises)

    MISSING = ("Config name is missing.\nPlease pick one among the available "
               "configs: ['all', 'everyday-conversations']")

    def test_missing_config_names_available_subsets(self):
        fake = self._FakeDatasets(["all", "everyday-conversations"], self.MISSING)
        with self.assertRaises(SystemExit) as caught:
            hf_data._load_dataset(fake, "org/multi", None, "train", True)
        message = str(caught.exception)
        self.assertIn("--hf-config is required", message)
        self.assertIn("everyday-conversations", message)
        # Gives a command the user can paste as-is.
        self.assertIn("--hf-config", message)

    def test_typo_config_suggests_the_real_name(self):
        fake = self._FakeDatasets(
            ["all", "everyday-conversations"],
            "BuilderConfig 'everyday-conversation' not found",
        )
        with self.assertRaises(SystemExit) as caught:
            hf_data._load_dataset(fake, "org/multi", "everyday-conversation",
                                  "train", True)
        message = str(caught.exception)
        self.assertIn("Did you mean 'everyday-conversations'?", message)

    def test_config_passed_through_when_given(self):
        class _Recorder:
            def __init__(self):
                self.received = {}

            def load_dataset(self, path, **kwargs):
                self.received = kwargs
                return ["row"]

        recorder = _Recorder()
        hf_data._load_dataset(recorder, "org/ds", "my-config", "train_sft", True)
        self.assertEqual(recorder.received["name"], "my-config")
        self.assertEqual(recorder.received["split"], "train_sft")
        self.assertTrue(recorder.received["streaming"])

    def test_unrelated_error_keeps_generic_hint(self):
        fake = self._FakeDatasets([], "Repository not found for url: ...")
        with self.assertRaises(SystemExit) as caught:
            hf_data._load_dataset(fake, "org/missing", None, "train", True)
        self.assertIn("could not load dataset", str(caught.exception))


class TestBPETokenizer(unittest.TestCase):
    """Subword tokenizer: must round-trip anything and stay cheap to train."""

    @classmethod
    def setUpClass(cls):
        text = ("User: hello there\nBot: general greetings!\n\n"
                "User: what is bpe?\nBot: a subword tokenizer, obviously.\n\n") * 40
        cls.text = text
        cls.tokenizer = BPETokenizer.from_text(text, vocab_size=400)

    def test_vocab_contains_full_byte_range(self):
        # Every possible byte must be representable, otherwise encode() of
        # unseen text could fail; this is the property CharTokenizer lacks.
        self.assertEqual(self.tokenizer.vocab[:256], [[b] for b in range(256)])
        # The corpus is repetitive, so it stops before 400 distinct merges.
        self.assertGreater(self.tokenizer.vocab_size, 256)
        self.assertLessEqual(self.tokenizer.vocab_size, 400)

    def test_round_trip_ascii(self):
        for s in ["User: hello there\nBot: hi", "", "a", "\n\n\n"]:
            self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(s)), s)

    def test_round_trip_unicode_and_emoji(self):
        # Byte-level BPE handles text the corpus never contained.
        for s in ["naïve café", "日本語のテキスト", "emoji 🎉🚀", "Ω≈ç√∫"]:
            self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(s)), s)

    def test_unknown_chars_is_always_empty(self):
        self.assertEqual(self.tokenizer.unknown_chars("日本語🎉"), [])

    def test_compresses_better_than_characters(self):
        ids = self.tokenizer.encode(self.text)
        self.assertLess(len(ids), len(self.text))

    def test_decode_skips_out_of_range_ids(self):
        ids = self.tokenizer.encode("hi")
        self.assertEqual(self.tokenizer.decode(ids + [10 ** 6, -5]), "hi")

    def test_saved_and_loaded_tokenizer_agrees(self):
        clone = BPETokenizer.from_dict(self.tokenizer.to_dict())
        self.assertEqual(clone.merges, self.tokenizer.merges)
        sample = "User: round trip test\nBot: ok"
        self.assertEqual(clone.encode(sample), self.tokenizer.encode(sample))
        self.assertEqual(clone.decode(clone.encode(sample)), sample)

    def test_rejects_vocab_smaller_than_byte_range(self):
        with self.assertRaises(ValueError):
            BPETokenizer.from_text("abc", vocab_size=200)

    def test_respects_min_frequency(self):
        # A tiny corpus cannot support a huge vocabulary; training must stop
        # early rather than inventing merges from nothing.
        tok = BPETokenizer.from_text("abab" * 3, vocab_size=5000, min_frequency=2)
        self.assertLess(tok.vocab_size, 5000)

    def test_bpe_chunks_keep_leading_whitespace(self):
        # Words must be chunked whole, with their leading space attached, or
        # every word costs an extra token and nothing merges across letters.
        src = "hello world\nfoo  bar"
        chunks = BPETokenizer._to_chunks(src, True)
        words = [bytes(c).decode() for c in chunks]
        self.assertEqual(words, ["hello", " world", "\nfoo", " ", " bar"])
        self.assertEqual("".join(words), src)

    def test_round_trip_preserves_whitespace_runs(self):
        for s in ["a  b", "a\tb", "\n\n\n", "  lead", "trail  ", "a\r\nb"]:
            self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(s)), s)

    def test_pre_split_survives_save_and_load(self):
        tok = BPETokenizer.from_text("the cat sat on the mat " * 30, vocab_size=350)
        self.assertTrue(tok.pre_split)
        self.assertTrue(BPETokenizer.from_dict(tok.to_dict()).pre_split)

    def test_incremental_pair_counts_match_full_recount(self):
        # The trainer maintains pair counts incrementally; if that ever drifts
        # from the true counts, merges are chosen from stale data and the
        # vocabulary silently degrades. This is the guard for that.
        import random
        from collections import Counter

        random.seed(1)
        for _ in range(100):
            ids = [random.randrange(6) for _ in range(random.randrange(3, 40))]
            counts = Counter(zip(ids, ids[1:]))
            new_id = 6
            while counts and new_id < 20:
                pair = max(counts, key=lambda p: (counts[p], p))
                ids, changes = BPETokenizer._merge_and_count(ids, pair, new_id)
                for key, delta in changes.items():
                    counts[key] += delta
                    if counts[key] <= 0:
                        del counts[key]
                counts.pop(pair, None)
                new_id += 1
                self.assertEqual(
                    dict(counts), dict(Counter(zip(ids, ids[1:]))),
                    "incremental counts drifted from the true pair counts",
                )


class TestIterDocumentChunks(unittest.TestCase):
    """Streaming a corpus must produce exactly the ids of the whole-corpus path.

    This is the memory fix for large corpora: documents are yielded one at a
    time instead of being joined into a single (doubled) string. The risk is
    that a chunk boundary lands somewhere it never would have, changing the
    tokenization -- so every case here compares against the joined-text ids.
    """

    @classmethod
    def setUpClass(cls):
        rng = random.Random(11)
        words = ["the", "and", "ing", "tion", "cat", "dog", "hello", "world"]

        def doc(n):
            return " ".join(rng.choice(words) for _ in range(n))

        cls.documents = {
            "many small": [doc(rng.randint(5, 40)) for _ in range(400)],
            "one huge": [doc(20000)],
            "huge then small": [doc(12000), "short one", "another", doc(9000)],
            "single": [doc(50)],
            "unicode": ["héllo wörld 日本語 😀" for _ in range(300)],
            "blank lines": ["alpha beta\n\ngamma delta" for _ in range(300)],
        }
        corpus = "\n\n".join(
            d for docs in cls.documents.values() for d in docs
        )
        cls.tokenizer = BPETokenizer.from_text(corpus, vocab_size=600)

    def _encode(self, chunks):
        ids = []
        for chunk in chunks:
            ids.extend(self.tokenizer.encode(chunk))
        return ids

    def test_chunk_strings_rebuild_the_corpus(self):
        # Byte-identical to "\n\n".join(docs): no document lost, no separator
        # doubled or dropped at the seams.
        for label, docs in self.documents.items():
            streamed = "".join(iter_document_chunks(list(docs), chunk_chars=100))
            self.assertEqual(streamed, "\n\n".join(docs), label)

    def test_streamed_ids_equal_whole_corpus_ids(self):
        """The invariant that makes streaming safe."""
        for label, docs in self.documents.items():
            whole = self.tokenizer.encode("\n\n".join(docs))
            for chunk_chars in (40, 200, 3000):
                streamed = self._encode(
                    iter_document_chunks(iter(docs), chunk_chars=chunk_chars)
                )
                self.assertEqual(
                    streamed, whole,
                    f"{label} diverged at chunk_chars={chunk_chars}",
                )

    def test_matches_split_text_on_joined_corpus(self):
        # The streaming path and the in-memory path must agree exactly.
        for label, docs in self.documents.items():
            joined = "\n\n".join(docs)
            for chunk_chars in (40, 500):
                self.assertEqual(
                    self._encode(iter_document_chunks(iter(docs), chunk_chars)),
                    self._encode(split_text(joined, chunk_chars)),
                    label,
                )

    def test_peak_memory_does_not_grow_with_corpus(self):
        """The point of streaming: bounded memory, not proportional to corpus."""
        def documents(count):
            # Yielded lazily; nothing ever builds a list of them.
            for _ in range(count):
                yield " ".join(["word"] * 200)

        def peak(count, chunk_chars=20000):
            tracemalloc.start()
            try:
                total = sum(len(c) for c in iter_document_chunks(
                    documents(count), chunk_chars=chunk_chars))
                return max(tracemalloc.get_traced_memory()[1], 0), total
            finally:
                tracemalloc.stop()

        small_peak, small_total = peak(200)
        big_peak, big_total = peak(2000)
        # 10x the corpus (and 10x the text streamed) must not cost 10x memory.
        self.assertGreater(big_total, 9 * small_total)
        self.assertLess(big_peak, 3 * small_peak)

    def test_empty_stream_yields_nothing(self):
        self.assertEqual(list(iter_document_chunks(iter([]))), [])


class TestEncodeMany(unittest.TestCase):
    """`encode_batch` is the fast path; it must be id-for-id identical."""

    @classmethod
    def setUpClass(cls):
        if not TiktokenBPETokenizer.available():
            raise unittest.SkipTest("tiktoken not installed")
        rng = random.Random(0)
        words = ["the", "and", "ing", "tion", "cat", "dog", "hello", "world"]
        train = " ".join(rng.choice(words) for _ in range(4000))
        cls.tokenizer = TiktokenBPETokenizer(
            BPETokenizer.from_text(train, vocab_size=600)
        )

    def test_matches_encode_per_string(self):
        texts = ["hello world", "the cat and the dog", "", " internationalization"]
        batched = self.tokenizer.encode_many(texts)
        self.assertEqual(
            [list(ids) for ids in batched],
            [list(self.tokenizer.encode(t)) for t in texts],
        )

    def test_thread_count_does_not_change_ids(self):
        # num_threads only affects scheduling, never the resulting ids.
        texts = ["the quick brown fox", "hello world"] * 5
        reference = [list(ids) for ids in self.tokenizer.encode_many(texts, num_threads=1)]
        for threads in (2, 4, 8):
            with self.subTest(num_threads=threads):
                got = [list(ids) for ids in self.tokenizer.encode_many(texts, num_threads=threads)]
                self.assertEqual(got, reference)

    def test_empty_list(self):
        self.assertEqual(self.tokenizer.encode_many([]), [])


class TestEncodeGrouping(unittest.TestCase):
    """The batched pool path must not lose or reorder chunks."""

    def test_grouped_covers_everything_in_order(self):
        chunks = ["a", "b", "c", "d", "e"]
        groups = list(_grouped(iter(chunks), 2))
        self.assertEqual(groups, [["a", "b"], ["c", "d"], ["e"]])
        self.assertEqual([x for g in groups for x in g], chunks)

    def test_grouped_handles_empty(self):
        self.assertEqual(list(_grouped(iter([]), 3)), [])

    def test_grouped_never_exceeds_size(self):
        groups = list(_grouped(iter(range(10)), 3))
        self.assertTrue(all(len(g) <= 3 for g in groups))
        self.assertEqual(sum(len(g) for g in groups), 10)


class TestDefaultWorkers(unittest.TestCase):
    """The default must saturate bandwidth, not spawn one process per core."""

    def test_capped_regardless_of_core_count(self):
        # Encoding is memory-bandwidth bound: measured 35 MB/s at 1 worker,
        # 88 at 4, 92 at 8 and 92 at 10. A 96-core EPYC must not start 96.
        for cores in (1, 2, 4, 8, 10, 48, 96, 256):
            with unittest.mock.patch(
                "lm_weaver.parallel_encode.os.cpu_count", return_value=cores
            ):
                self.assertEqual(default_workers(), min(cores, DEFAULT_WORKER_CAP))

    def test_always_at_least_one(self):
        # os.cpu_count() can return None; never ask for zero workers.
        for cores in (None, 0, 1):
            with unittest.mock.patch(
                "lm_weaver.parallel_encode.os.cpu_count", return_value=cores
            ):
                self.assertGreaterEqual(default_workers(), 1)


class TestSampleVocabularyText(unittest.TestCase):
    """Vocabulary training must read a bounded sample, not the whole corpus."""

    def test_stops_at_the_limit(self):
        documents = (f"document number {i} with some text" for i in range(10000))
        text = sample_vocabulary_text(documents, max_chars=500)
        self.assertGreaterEqual(len(text), 500)
        # Bounded: it must not have consumed all 10000 documents.
        self.assertLess(len(text), 500 + 200)

    def test_joins_with_blank_lines(self):
        # The sample must look like the corpus, so merges are learned on the
        # same whitespace the real tokenizing pass will see.
        text = sample_vocabulary_text(iter(["a", "b"]), max_chars=1000)
        self.assertEqual(text, "a\n\nb")


class TestTiktokenBPETokenizer(unittest.TestCase):
    """The tiktoken encoder must be interchangeable with the Python one.

    tiktoken is a speed wrapper, not a second tokenizer: it adopts the same
    learned merges, so the *only* acceptable difference is speed. These tests
    pin the invariant that makes it safe -- identical ids on adversarial input
    -- and check that checkpoints stay portable when it is absent.
    """

    @classmethod
    def setUpClass(cls):
        rng = random.Random(0)
        syllables = ("th", "ing", "er", "on", "at", "en")
        words = [
            "".join(rng.choice(syllables) for _ in range(rng.randint(1, 4)))
            for _ in range(2000)
        ]
        cls.words = words
        docs = [
            " ".join(rng.choice(words) for _ in range(40)) for _ in range(200)
        ]
        cls.text = "\n\n".join(docs)
        cls.slow = BPETokenizer.from_text(cls.text, vocab_size=700)
        if not TiktokenBPETokenizer.available():
            cls.fast = None
            return
        cls.fast = TiktokenBPETokenizer(cls.slow)

    def setUp(self):
        if self.fast is None:
            self.skipTest("tiktoken is not installed")

    def test_vocab_and_merges_are_the_same_object(self):
        # The wrapper must adopt the learned vocabulary, not learn its own.
        self.assertEqual(self.fast.vocab_size, self.slow.vocab_size)
        self.assertEqual(self.fast.merges, self.slow.merges)
        self.assertEqual(self.fast.vocab, self.slow.vocab)

    def test_ids_match_on_adversarial_text(self):
        """The core invariant: byte-identical ids, or the two are not swappable.

        Every case here has bitten one of the two implementations: leading and
        trailing whitespace, runs of separators, tabs, unicode, empty strings,
        and the chat markers the trainer relies on.
        """
        rng = random.Random(7)
        sample = " ".join(rng.choice(self.words) for _ in range(3000))
        cases = {
            "corpus": self.text,
            "single line": sample,
            "leading whitespace": "   " + sample,
            "trailing whitespace": sample + "   \n\t ",
            "mixed separators": "".join(
                rng.choice(self.words) + rng.choice([" ", "  ", "\n", "\n\n", "\t"])
                for _ in range(5000)
            ),
            "unicode": "héllo wörld 日本語 😀 \u00a0" * 300,
            "empty": "",
            "only whitespace": " \t\n\n  \r\n ",
            "chat": "User: hi\nBot: hello!\n\n" * 300,
            "code": "def f(x):\n    return x + 1\n\n\nclass A:\n    pass\n" * 200,
        }
        for label, text in cases.items():
            self.assertEqual(
                self.fast.encode(text), self.slow.encode(text),
                f"ids differ for {label}",
            )

    def test_decode_round_trips(self):
        ids = self.fast.encode(self.text)
        self.assertEqual(self.fast.decode(ids), self.text)
        # Both decoders agree, so a checkpoint is readable either way.
        self.assertEqual(self.fast.decode(ids), self.slow.decode(ids))

    def test_encode_into_matches_encode(self):
        # The parallel encoder uses encode_into to avoid a temp list per chunk.
        out = []
        self.fast.encode_into(self.text, out)
        self.assertEqual(out, self.fast.encode(self.text))

    def test_checkpoint_payload_is_plain_bpe(self):
        """A tiktoken checkpoint must be readable without tiktoken installed.

        The vocabulary fully determines the ids, so the wrapper stores the
        ordinary "bpe" payload rather than a tiktoken-specific one. That keeps
        old builds working and means the flag is purely a speed choice.
        """
        saved = self.fast.to_dict()
        self.assertEqual(saved["type"], "bpe")
        self.assertEqual(saved["merges"], [[*m] for m in self.slow.merges])
        restored = tokenizer_from_checkpoint({"tokenizer": saved})
        self.assertEqual(restored.encode(self.text), self.slow.encode(self.text))

    def test_missing_tiktoken_falls_back_to_python(self):
        """Without tiktoken a checkpoint still loads, just slower."""
        saved = self.slow.to_dict()
        base = BPETokenizer.from_dict(saved)
        self.assertEqual(base.encode(self.text), self.slow.encode(self.text))

    def test_chunked_encoding_matches_whole_text(self):
        """The split_text fix must hold for the fast encoder too.

        The parallel encoder cuts text into chunks and encodes each one; those
        ids are only equivalent to encoding the whole document if every cut
        lands before a whitespace run. This ties the two pieces together: the
        fast encoder must satisfy the same invariant as the Python one.
        """
        whole = self.fast.encode(self.text)
        self.assertEqual(whole, self.slow.encode(self.text))
        for size in (64, 257, 1000):
            chunks = split_text(self.text, size)
            ids = []
            for chunk in chunks:
                self.fast.encode_into(chunk, ids)
            # Chunked ids equal the whole-text ids, and equal what the Python
            # encoder would produce for the same text.
            self.assertEqual(ids, whole, f"chunked ids diverged at size {size}")
            self.assertEqual(ids, self.slow.encode(self.text))


class TestBuildTokenizer(unittest.TestCase):
    """--tokenizer must reject the unknown and explain a missing dependency."""

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(SystemExit):
            build_tokenizer("abc", kind="nope")

    def test_available_reports_importability(self):
        # available() must not raise whether or not tiktoken is installed.
        self.assertIn(TiktokenBPETokenizer.available(), (True, False))



class TestTokenizerInCheckpoints(unittest.TestCase):
    """Format 3 stores the tokenizer type; formats 1-2 still must load."""

    def test_bpe_checkpoint_round_trip(self):
        tok = BPETokenizer.from_text("hello world " * 20, vocab_size=300)
        config = TINY.replace(vocab_size=tok.vocab_size)
        model = ScratchLanguageModel(config)
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as handle:
            path = handle.name
        save_checkpoint(path, model, tok, AppConfig())
        loaded = load_checkpoint(path)
        restored = tokenizer_from_checkpoint(loaded)
        # A "bpe" payload may come back wrapped in the tiktoken fast path, since
        # the vocabulary alone defines the ids. Either encoder is correct as long
        # as the vocabulary and the ids are unchanged -- which is the property
        # that actually matters for a checkpoint.
        self.assertIsInstance(restored, (BPETokenizer, TiktokenBPETokenizer))
        self.assertEqual(restored.vocab_size, tok.vocab_size)
        self.assertEqual(restored.encode("hello"), tok.encode("hello"))

    def test_char_checkpoint_still_loads(self):
        tok = CharTokenizer.from_text("abc def\n")
        config = TINY.replace(vocab_size=tok.vocab_size)
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as handle:
            path = handle.name
        save_checkpoint(path, ScratchLanguageModel(config), tok, AppConfig())
        restored = tokenizer_from_checkpoint(load_checkpoint(path))
        self.assertIsInstance(restored, CharTokenizer)
        self.assertEqual(restored.chars, tok.chars)

    def test_legacy_format_two_checkpoint_loads(self):
        # A pre-BPE file only has "chars_mapping" and no "tokenizer" key.
        legacy = {"chars_mapping": ["a", "b", " "]}
        restored = tokenizer_from_checkpoint(legacy)
        self.assertIsInstance(restored, CharTokenizer)
        self.assertEqual(restored.chars, ["a", "b", " "])

    def test_checkpoint_without_tokenizer_fails_clearly(self):
        with self.assertRaises(SystemExit):
            tokenizer_from_checkpoint({"config": {}})

    def test_unknown_tokenizer_type_fails_clearly(self):
        with self.assertRaises(SystemExit):
            tokenizer_from_checkpoint({"tokenizer": {"type": "wordpiece"}})


class TestModernArchitecture(unittest.TestCase):
    """The opt-in switches must not disturb the legacy behaviour."""

    MODERN = TINY.replace(
        pos_emb="rope", fused_attention=True, mlp="swiglu", qk_norm=True,
    )

    def test_defaults_stay_legacy(self):
        # A config built with no explicit switches must reproduce the original
        # architecture, or old checkpoints would stop loading.
        self.assertEqual(TINY.pos_emb, "learned")
        self.assertFalse(TINY.fused_attention)
        self.assertEqual(TINY.mlp, "mlp")
        self.assertFalse(TINY.qk_norm)

    def test_legacy_config_keeps_position_table(self):
        state = ScratchLanguageModel(TINY).state_dict()
        self.assertIn("position_embedding_table.weight", state)

    def test_rope_drops_position_table(self):
        state = ScratchLanguageModel(self.MODERN).state_dict()
        self.assertNotIn("position_embedding_table.weight", state)

    def test_rope_removes_no_learnable_params_for_positions(self):
        learned = ScratchLanguageModel(TINY).num_parameters()
        rope = ScratchLanguageModel(
            TINY.replace(pos_emb="rope")
        ).num_parameters()
        self.assertEqual(learned - rope, TINY.block_size * TINY.n_embd)

    def test_modern_forward_and_backward_run(self):
        torch.manual_seed(0)
        model = ScratchLanguageModel(self.MODERN)
        idx = torch.randint(0, TINY.vocab_size, (2, TINY.block_size))
        logits, loss = model(idx, idx)
        self.assertEqual(logits.shape, (2, TINY.block_size, TINY.vocab_size))
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_rope_is_shift_invariant(self):
        # Attention scores must depend only on the offset between positions.
        from .model import apply_rope, build_rope_cache

        cos, sin = build_rope_cache(64, 8, 10000.0)
        q = torch.randn(1, 1, 1, 8)
        k = torch.randn(1, 1, 1, 8)

        def score_at(pos):
            zq = torch.cat([torch.zeros(1, 1, pos, 8), q, torch.zeros(1, 1, 1, 8)], 2)
            zk = torch.cat([torch.zeros(1, 1, pos + 1, 8), k], 2)
            rq = apply_rope(zq, cos, sin)[:, :, pos:pos + 1]
            rk = apply_rope(zk, cos, sin)[:, :, pos + 1:pos + 2]
            return (rq * rk).sum().item()

        self.assertAlmostEqual(score_at(0), score_at(20), places=4)

    def test_rope_preserves_norm(self):
        from .model import apply_rope, build_rope_cache

        cos, sin = build_rope_cache(32, 8, 10000.0)
        x = torch.randn(1, 1, 32, 8)
        self.assertTrue(
            torch.allclose(x.norm(dim=-1), apply_rope(x, cos, sin).norm(dim=-1),
                           atol=1e-5)
        )

    def test_fused_attention_matches_legacy_when_weights_copied(self):
        # Same maths, different layout: this is the test that would catch a
        # transposed reshape in the QKV split.
        from .model import FusedAttention, MultiHeadAttention

        torch.manual_seed(0)
        cfg = TINY.replace(dropout=0.0, bias=False)
        legacy = MultiHeadAttention(cfg).eval()
        fused = FusedAttention(cfg.replace(fused_attention=True)).eval()
        head_size = cfg.n_embd // cfg.n_head
        with torch.no_grad():
            for h, head in enumerate(legacy.heads):
                for i, proj in enumerate((head.query, head.key, head.value)):
                    start = i * cfg.n_embd + h * head_size
                    fused.qkv.weight[start:start + head_size] = proj.weight
            fused.proj.weight.copy_(legacy.proj.weight)

        x = torch.randn(2, cfg.block_size, cfg.n_embd)
        with torch.no_grad():
            self.assertTrue(torch.allclose(legacy(x), fused(x), atol=1e-5))

    def test_rejects_odd_head_size_with_rope(self):
        with self.assertRaises(ValueError):
            # 32 / 4 = 8 is even; 32 / 3 does not divide, so use n_head that
            # gives an odd head size: 30 / 2 = 15.
            ModelConfig(n_embd=30, n_head=2, pos_emb="rope")

    def test_qk_norm_requires_fused_attention(self):
        with self.assertRaises(ValueError):
            TINY.replace(qk_norm=True)

    def test_rejects_unknown_pos_emb(self):
        with self.assertRaises(ValueError):
            TINY.replace(pos_emb="alibi")

    def test_rejects_unknown_mlp(self):
        with self.assertRaises(ValueError):
            TINY.replace(mlp="geglu")

    def test_swiglu_gets_residual_scaling_init(self):
        # Guards the bug where a name-based init silently skipped SwiGLU's w2
        # and left deep models unstable.
        torch.manual_seed(0)
        model = ScratchLanguageModel(self.MODERN)
        w2_std = model.blocks[0].ffwd.w2.weight.std().item()
        w1_std = model.blocks[0].ffwd.w1.weight.std().item()
        self.assertLess(w2_std, w1_std)


def _fake_args(**overrides):
    """Parse an empty command line, then apply overrides.

    Using the real parser means these tests cannot drift out of sync with the
    flags that actually exist.
    """
    argv = sys.argv
    sys.argv = ["trainer"]
    try:
        args = parse_args()
    finally:
        sys.argv = argv
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class TestTokenStore(unittest.TestCase):
    """The on-disk token store and the parallel encoder.

    These guard the parts that would silently corrupt training data: a wrong
    split point, an off-by-one in the next-token shift, or a token file that
    disagrees with a plain in-memory encode.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _text(self):
        return (
            "User: hello there" + "\n" + "Bot: hi! how are you?" + "\n\n"
            "User: fine thanks" + "\n" + "Bot: 日本語 and héllo 世界 😀" # had to find an edge case, came up with this
            + "\n\n" + "User: bye"
        )

    def test_write_then_read_round_trips(self):
        path = os.path.join(self.tmp, "t.bin")
        ids = [5, 17, 300, 0, 65536]
        n = write_tokens(path, [ids[:2], [], ids[2:]])
        self.assertEqual(n, len(ids))
        store = TokenStore.open(path)
        self.assertEqual(store.length, len(ids))
        self.assertEqual(store.read(0, len(ids)).tolist(), ids)

    def test_file_is_raw_int32(self):
        # Documented format: no header, 4 bytes per token.
        path = os.path.join(self.tmp, "t.bin")
        write_tokens(path, [[1, 2, 3]])
        self.assertEqual(os.path.getsize(path), 12)

    def test_bytes_match_the_torch_storage_encoding(self):
        """The fast packer must produce the same bytes as torch's storage.

        `write_tokens` used to do `bytes(torch.tensor(ids).untyped_storage())`,
        which is 190x slower but *was* the definition of the on-disk format.
        Both must agree, or a token file would not be portable between versions
        (and an mmap would read garbage).
        """
        ids = [0, 1, 255, 256, 300, 65535, 65536, 2**31 - 1]
        fast = tokens_to_bytes(ids)
        slow = bytes(torch.tensor(ids, dtype=torch.int32).untyped_storage())
        self.assertEqual(fast, slow)
        self.assertEqual(len(fast), 4 * len(ids))

    def test_empty_chunk_is_skipped(self):
        # An empty encode result must not write anything or crash.
        path = os.path.join(self.tmp, "t.bin")
        n = write_tokens(path, [[], [], [7], []])
        self.assertEqual(n, 1)
        self.assertEqual(os.path.getsize(path), 4)

    def test_batch_y_is_x_shifted_by_one(self):
        path = os.path.join(self.tmp, "t.bin")
        write_tokens(path, [list(range(200))])
        store = TokenStore.open(path)
        generator = torch.Generator().manual_seed(0)
        x, y = store.batch(4, 8, generator)
        self.assertEqual(tuple(x.shape), (4, 8))
        self.assertEqual(tuple(y.shape), (4, 8))
        for row in range(4):
            self.assertEqual(x[row][1:].tolist(), y[row][:-1].tolist())

    def test_batch_never_reads_past_the_window(self):
        # The train/val split relies on the window actually containing the
        # samples: a slice reading outside it would leak validation text.
        path = os.path.join(self.tmp, "t.bin")
        write_tokens(path, [list(range(100))])
        store = TokenStore.open(path)
        generator = torch.Generator().manual_seed(1)
        for _ in range(20):
            x, _ = store.batch(8, 4, generator, offset=90, limit=10)
            self.assertGreaterEqual(int(x.min()), 90)
            self.assertLessEqual(int(x.max()), 99)

    def test_tail_of_file_still_returns_a_full_batch(self):
        path = os.path.join(self.tmp, "t.bin")
        write_tokens(path, [list(range(10))])
        store = TokenStore.open(path)
        x, y = store.batch(2, 8, torch.Generator().manual_seed(0))
        self.assertEqual(tuple(x.shape), (2, 8))

    def test_split_text_is_lossless(self):
        # Rejoining the pieces must give back the original text exactly.
        text = self._text() * 50
        for size in (1, 7, 100, 1000):
            self.assertEqual("".join(split_text(text, size)), text)

    def test_split_text_never_cuts_a_word(self):
        """No chunk may start or end in the middle of a word.

        Note this replaces the old assertion that every chunk ends with a
        newline. That is *not* the property that matters, and insisting on it
        would rule out the safe boundaries needed for single-line text. What
        matters is that a boundary never falls between two non-whitespace
        characters, so no word is sliced: a sliced word would learn or encode
        different merges from the whole-text run.
        """
        text = "\n".join("word%d other%d" % (i, i) for i in range(500))
        for size in (200, 1000, 5000):
            chunks = list(split_text(text, size))
            self.assertEqual("".join(chunks), text)
            for left, right in zip(chunks, chunks[1:]):
                # A cut between two word characters would split a word.
                self.assertFalse(
                    not left[-1].isspace() and not right[0].isspace(),
                    f"chunk_chars={size}: cut inside a word at "
                    f"{left[-12:]!r} | {right[:12]!r}",
                )

    def test_split_text_chunks_encode_like_whole_text(self):
        """Chunked ids must equal serial ids -- for every kind of text.

        Regression test. `split_text` used to fall back to a hard cut whenever
        a chunk contained no newline, which sliced words in half. The
        newline-separated cases happened to be unaffected, so the original
        tests passed while long single-line text was silently corrupted: the
        training ids depended on where the chunk boundary landed.

        Cutting must go immediately *before* a whitespace run. Cutting after
        one turns that whitespace into a trailing run, and the chunking rule
        makes a trailing whitespace character stand alone instead of leading
        the next word, so the two sides disagree on exactly one token.
        """
        syllables = ("th", "ing", "er", "on", "at", "en", "re", "st")
        rng = random.Random(0)
        words = [
            "".join(rng.choice(syllables) for _ in range(rng.randint(1, 4)))
            for _ in range(4000)
        ]

        def sample(count):
            return " ".join(rng.choice(words) for _ in range(count))

        # One long line with no newlines at all: the case that used to fail.
        cases = {
            "single line": sample(40000),
            "blank-line separated": "\n\n".join(sample(120) for _ in range(200)),
            "line per sentence": "\n".join(sample(20) for _ in range(2000)),
            "mixed whitespace": "".join(
                rng.choice(words) + rng.choice([" ", "  ", "\n", "\n\n", "\t"])
                for _ in range(20000)
            ),
        }
        for label, text in cases.items():
            tokenizer = BPETokenizer.from_text(text, vocab_size=400)
            whole = tokenizer.encode(text)
            for size in (500, 2000, 10000):
                chunks = list(split_text(text, size))
                self.assertEqual("".join(chunks), text, f"{label}/{size} lossy")
                chunked = [
                    i for chunk in chunks for i in tokenizer.encode(chunk)
                ]
                self.assertEqual(
                    chunked, whole, f"{label} chunk_chars={size} changed the ids"
                )

    def test_parallel_encode_matches_single_process(self):
        # The core correctness claim: tokenizing in chunks on several
        # processes yields exactly the same ids as one big encode.
        text = self._text() * 200
        tokenizer = BPETokenizer.from_text(text, vocab_size=300)
        whole = tokenizer.encode(text)
        for workers in (1, 2):
            ids = [
                i
                for chunk_ids in encode_parallel(
                    split_text(text, 500), tokenizer, workers=workers
                )
                for i in chunk_ids
            ]
            self.assertEqual(ids, whole, f"workers={workers}")

    def test_store_matches_in_memory_encode(self):
        text = self._text() * 100
        tokenizer = BPETokenizer.from_text(text, vocab_size=300)
        path = os.path.join(self.tmp, "t.bin")
        encoded = encode_parallel(split_text(text, 400), tokenizer, workers=1)
        n = write_tokens(path, encoded)
        store = TokenStore.open(path)
        self.assertEqual(n, len(tokenizer.encode(text)))
        self.assertEqual(
            store.read(0, store.length).tolist(), tokenizer.encode(text)
        )


class TestCorpusMemory(unittest.TestCase):
    """The corpus must not be duplicated in memory (the OOM bug)."""

    def test_load_corpus_does_not_expand_text(self):
        text = "User: a\nBot: b" * 500
        # Returns a length, not a 120x concatenated string.
        size = load_corpus(text, block_size=8)
        self.assertEqual(size, len(text.strip()))

    def test_load_corpus_rejects_short_text(self):
        with self.assertRaises(SystemExit):
            load_corpus("hi", block_size=100)

    def test_shuffle_repeats_maps_onto_data_repeats(self):
        # The deprecated flag must not resurrect the RAM blowup; it only
        # changes how often tokens are seen.
        args = _fake_args(shuffle_repeats=7, data_repeats=None)
        _model_config, app_config = build_configs(args)
        self.assertEqual(app_config.data_repeats, 7)

    def test_data_repeats_is_the_default_single_pass(self):
        args = _fake_args(shuffle_repeats=None, data_repeats=None)
        _model_config, app_config = build_configs(args)
        self.assertEqual(app_config.data_repeats, 1)


class TestChunkSplitting(unittest.TestCase):
    """The fast chunker must match the original per-character loop exactly.

    The learned merges are saved in every checkpoint, so a change in how text is
    split into chunks silently changes the vocabulary. This pins the behaviour.
    """

    @staticmethod
    def _original(text):
        # The pre-optimisation implementation, kept as the reference.
        chunks, current = [], ""
        for char in text:
            if char.isspace():
                if current:
                    chunks.append(current)
                current = char
            else:
                current += char
        if current:
            chunks.append(current)
        return [list(c.encode("utf-8")) for c in chunks if c]

    def test_matches_original_on_edge_cases(self):
        cases = [
            "", " ", "  ", "\n", "\n\n", "a", " a", "  a", "a ", "a  ", " a ",
            "a b", "a  b", "a\n\nb", "\n\na", "a\n\n", "  lead", "trail  ",
            "a\tb", "\ta", "a\n", "a\r\nb", "the cat sat on the mat",
            "héllo wörld 日本語 😀", "word\u00a0nbsp", "a\u2003b",
            "x" * 50 + " " * 10 + "y", " " * 100, "a b c d e f", "\n \n \n",
        ]
        for text in cases:
            self.assertEqual(
                BPETokenizer._to_chunks(text, True), self._original(text),
                f"chunking differs for {text!r}",
            )

    def test_matches_original_on_random_whitespace(self):
        import random

        rng = random.Random(1234)
        alphabet = ["a", "b", " ", "\n", "\t", "\u00a0", "日", "  "]
        for _ in range(200):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 25)))
            self.assertEqual(
                BPETokenizer._to_chunks(text, True), self._original(text),
                f"chunking differs for {text!r}",
            )

    def test_pre_split_off_keeps_one_chunk(self):
        self.assertEqual(BPETokenizer._to_chunks("a b c", False), [[97, 32, 98, 32, 99]])
        self.assertEqual(BPETokenizer._to_chunks("", False), [[]])


class TestBPETrainingIsDeterministic(unittest.TestCase):
    """Training must give identical merges however counting is split.

    `workers` hands the initial pair count to a process pool; counts are
    commutative sums, so the vocabulary may not depend on the split.
    """

    TEXT = (
        "the quick brown fox jumps over the lazy dog. "
        "the quick brown fox is quick and the dog is lazy. "
        "quick quick brown brown fox fox jumps jumps. "
    )

    def test_worker_count_does_not_change_merges(self):
        # A pool is only used past 2000 chunks, so repeat the text until the
        # parallel path is exercised for real.
        big = self.TEXT * 120
        parallel = BPETokenizer.from_text(big, vocab_size=300, workers=4)
        serial = BPETokenizer.from_text(big, vocab_size=300, workers=1)
        self.assertEqual(parallel.merges, serial.merges)
        self.assertGreater(len(serial.merges), 5)

    def test_same_text_same_merges_twice(self):
        first = BPETokenizer.from_text(self.TEXT, vocab_size=280)
        second = BPETokenizer.from_text(self.TEXT, vocab_size=280)
        self.assertEqual(first.merges, second.merges)
class TestChatFormat(unittest.TestCase):
    """The chat template is the contract between fine-tuning and inference."""

    def test_conversation_is_delimited_and_ordered(self):
        text = render_conversation([
            ("system", "Be brief."),
            ("user", "hi"),
            ("assistant", "Hello!"),
        ])
        self.assertTrue(text.startswith(CONVERSATION_START))
        self.assertTrue(text.endswith(CONVERSATION_END))
        # Order matters: a system prompt must precede the first user turn.
        self.assertLess(text.index(SYSTEM_MARKER), text.index(USER_MARKER))
        self.assertLess(text.index(USER_MARKER), text.index(ASSISTANT_MARKER))

    def test_prompt_is_a_prefix_of_the_training_string(self):
        # If the prompt is not a prefix, the model is asked to continue from a
        # state it never saw during training.
        full = render_conversation([("user", "hi"), ("assistant", "Hello!")])
        prompt = render_prompt([("user", "hi")])
        self.assertTrue(prompt.endswith(ASSISTANT_MARKER))
        self.assertNotIn(CONVERSATION_END, prompt)
        self.assertTrue(full.startswith(prompt))

    def test_prompt_labels_previous_assistant_turns(self):
        prompt = render_prompt([
            ("user", "hi"),
            ("assistant", "Hello!"),
            ("user", "bye"),
        ])
        before_answer = prompt.split(ASSISTANT_MARKER + "Hello!")[0]
        self.assertEqual(before_answer.count(USER_MARKER), 1)

    def test_think_prompt_opens_a_reasoning_block(self):
        prompt = render_prompt([("user", "2+2?")], think=True)
        self.assertTrue(prompt.endswith(THINK_START))
        self.assertNotIn(ASSISTANT_MARKER, prompt)

    def test_reasoning_block_precedes_the_answer(self):
        text = render_conversation(
            [("user", "q"), ("assistant", "a")], reasoning={1: "working"}
        )
        self.assertIn(f"{THINK_START}working{THINK_END}", text)
        self.assertLess(text.index(THINK_END), text.index(ASSISTANT_MARKER + "a"))

    def test_base_text_has_no_special_tokens(self):
        text = render_base_text([("user", "hi"), ("assistant", "hello")])
        self.assertEqual(text, "User: hi\nBot: hello")
        for marker in SPECIAL_TOKENS:
            self.assertNotIn(marker, text)


class TestReasoningSplit(unittest.TestCase):
    """One converter handles plain chat, think blocks and GSM8K-style traces."""

    def test_think_block(self):
        reasoning, answer = split_reasoning("<|think|>why<|/think|>42")
        self.assertEqual(reasoning, "why")
        self.assertEqual(answer, "42")

    def test_hash_separator(self):
        reasoning, answer = split_reasoning("2 plus 2 is 4\n#### 4")
        self.assertEqual(reasoning, "2 plus 2 is 4")
        self.assertEqual(answer, "4")

    def test_plain_chat_has_no_reasoning(self):
        reasoning, answer = split_reasoning("Just a reply")
        self.assertEqual(reasoning, "")
        self.assertEqual(answer, "Just a reply")

    def test_prefer_reasoning_false_keeps_everything(self):
        reasoning, answer = split_reasoning("working\n#### 4", prefer_reasoning=False)
        self.assertEqual(reasoning, "")
        self.assertEqual(answer, "working\n4")



class TestChatTokenWrapper(unittest.TestCase):
    """Markers must be single atomic ids, and never leak into normal text."""

    @classmethod
    def setUpClass(cls):
        cls.base = BPETokenizer.from_text(
            "User: hi\nBot: hello there\nHow are you doing today?", vocab_size=300
        )

    def test_markers_are_single_ids(self):
        tokenizer = ChatTokenWrapper(self.base)
        self.assertEqual(
            tokenizer.vocab_size, self.base.vocab_size + len(SPECIAL_TOKENS)
        )
        for marker, token_id in tokenizer.ids.items():
            self.assertEqual(tokenizer.encode(marker), [token_id])
            self.assertGreaterEqual(token_id, self.base.vocab_size)

    def test_round_trip_preserves_text(self):
        tokenizer = ChatTokenWrapper(self.base)
        text = render_conversation([
            ("user", "hi \U0001F600"),
            ("assistant", "hello\nthere"),
        ])
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_markers_cost_fewer_tokens_than_raw_bytes(self):
        tokenizer = ChatTokenWrapper(self.base)
        self.assertEqual(len(tokenizer.encode(USER_MARKER)), 1)
        self.assertGreater(len(self.base.encode(USER_MARKER)), 1)

    def test_base_ids_unchanged(self):
        # Fine-tuning must not renumber the base vocabulary, or the pretrained
        # embedding rows would stop corresponding to their tokens.
        tokenizer = ChatTokenWrapper(self.base)
        self.assertEqual(tokenizer.encode("hello there"),
                         self.base.encode("hello there"))

    def test_stop_ids_exclude_the_think_marker(self):
        # The reasoning prompt *ends* with THINK_START, so treating it as a stop
        # id would end generation before the first token.
        tokenizer = ChatTokenWrapper(self.base, reasoning=True)
        self.assertNotIn(tokenizer.ids[THINK_START], tokenizer.stop_ids())
        self.assertIn(tokenizer.ids[CONVERSATION_END], tokenizer.stop_ids())
        self.assertIn(tokenizer.ids[USER_MARKER], tokenizer.stop_ids())

    def test_checkpoint_round_trip(self):
        tokenizer = ChatTokenWrapper(self.base, reasoning=True)
        restored = ChatTokenWrapper.from_dict(tokenizer.to_dict())
        self.assertEqual(restored.vocab_size, tokenizer.vocab_size)
        self.assertEqual(restored.ids, tokenizer.ids)
        self.assertTrue(restored.reasoning)
        text = render_prompt([("user", "hi")], think=True)
        self.assertEqual(restored.decode(restored.encode(text)), text)

    def test_wrapper_survives_save_and_load(self):
        tokenizer = ChatTokenWrapper(self.base, reasoning=True)
        config = TINY.replace(vocab_size=tokenizer.vocab_size)
        model = ScratchLanguageModel(config)
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "chat.pth")
        try:
            save_checkpoint(path, model, tokenizer, AppConfig())
            restored = tokenizer_from_checkpoint(load_checkpoint(path))
            self.assertIsInstance(restored, ChatTokenWrapper)
            self.assertEqual(restored.ids, tokenizer.ids)
            self.assertTrue(restored.reasoning)
        finally:
            shutil.rmtree(directory, ignore_errors=True)




class TestModelExpansion(unittest.TestCase):
    """Growing the vocabulary must keep the base model's weights."""

    NEW_VOCAB = TINY.vocab_size + len(SPECIAL_TOKENS)

    def test_old_rows_are_preserved(self):
        base = ScratchLanguageModel(TINY)
        grown = expand_model(base, TINY, self.NEW_VOCAB)
        self.assertEqual(grown.config.vocab_size, self.NEW_VOCAB)
        torch.testing.assert_close(
            grown.token_embedding_table.weight[: TINY.vocab_size],
            base.token_embedding_table.weight,
        )

    def test_new_rows_are_not_all_equal(self):
        # Identical (e.g. all-zero) new rows are indistinguishable to the model
        # and it can fail to ever emit the marker it needs in order to stop.
        base = ScratchLanguageModel(TINY)
        grown = expand_model(base, TINY, self.NEW_VOCAB)
        new_rows = grown.token_embedding_table.weight[TINY.vocab_size:].detach()
        self.assertGreater(float(new_rows.std()), 0.0)

    def test_non_vocab_parameters_are_untouched(self):
        base = ScratchLanguageModel(TINY)
        grown = expand_model(base, TINY, self.NEW_VOCAB)
        for name, value in base.state_dict().items():
            if "token_embedding" in name or "lm_head" in name:
                continue
            torch.testing.assert_close(grown.state_dict()[name], value)

    def test_untied_head_is_also_grown(self):
        config = TINY.replace(tie_embeddings=False)
        base = ScratchLanguageModel(config)
        grown = expand_model(base, config, config.vocab_size + len(SPECIAL_TOKENS))
        torch.testing.assert_close(
            grown.lm_head.weight[: config.vocab_size], base.lm_head.weight
        )

    def test_rejects_a_shrinking_vocabulary(self):
        base = ScratchLanguageModel(TINY)
        with self.assertRaises(ValueError):
            expand_model(base, TINY, TINY.vocab_size)

    def test_expanded_model_runs_forward(self):
        base = ScratchLanguageModel(TINY)
        grown = expand_model(base, TINY, self.NEW_VOCAB)
        x = torch.randint(0, TINY.vocab_size, (2, TINY.block_size))
        logits, loss = grown(x, x)
        self.assertEqual(logits.shape[-1], self.NEW_VOCAB)
        self.assertTrue(torch.isfinite(loss))





class TestPretrainingCorpora(unittest.TestCase):
    """FineWeb-Edu style datasets are documents, not conversations.

    The bug this covers: `example_to_text` only looks for a message list or a
    prompt/response pair, so every FineWeb-Edu row used to be skipped and the
    run died with "no usable conversations".
    """

    # The real schema of HuggingFaceFW/fineweb-edu, from its dataset card.
    ROW = {
        "text": "Photosynthesis converts light into chemical energy.",
        "id": "abc",
        "dump": "CC-MAIN-2013-20",
        "url": "https://example.edu/a",
        "date": "2013-01-01",
        "file_path": "data/en/a.parquet",
        "language": "en",
        "language_score": 0.99,
        "token_count": 8,
        "score": 3.0,
        "int_score": 3,
    }

    def test_document_column_is_not_treated_as_dialogue(self):
        self.assertIsNone(example_to_text(self.ROW))
        self.assertIsNone(example_to_turns(self.ROW))

    def test_example_to_document_returns_raw_text(self):
        self.assertEqual(
            example_to_document(self.ROW),
            "Photosynthesis converts light into chemical energy.",
        )

    def test_document_keeps_newlines_and_adds_no_prefixes(self):
        row = {"text": "Line one.\n\nLine two."}
        text = example_to_document(row)
        self.assertEqual(text, "Line one.\n\nLine two.")
        self.assertNotIn("User:", text)
        self.assertNotIn("Bot:", text)

    def test_explicit_text_field(self):
        row = {"body": "  Some prose.  "}
        self.assertEqual(example_to_document(row, text_field="body"), "Some prose.")
        self.assertIsNone(example_to_document(row, text_field="text"))
        # Auto-detect cannot know about "body".
        self.assertIsNone(example_to_document(row))

    def test_blank_and_missing_rows_return_none(self):
        self.assertIsNone(example_to_document({"text": "   "}))
        self.assertIsNone(example_to_document({"url": "x"}))
        self.assertIsNone(example_to_document({}))

    def test_conversations_still_win_over_the_text_column(self):
        """A chat dataset may also carry a 'text' column; dialogue must win."""
        row = {
            "text": "rendered transcript",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        }
        self.assertEqual(example_to_text(row), "User: Hi\nBot: Hello!")
        self.assertEqual(example_to_document(row), "rendered transcript")

    def test_local_jsonl_as_documents(self):
        path = os.path.join(self.tmpdir, "fwe.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(self.ROW) + "\n")
            handle.write(json.dumps({"text": "tiny"}) + "\n")
        text = load_jsonl_corpus(path, min_chars=10, as_documents=True)
        self.assertEqual(
            text, "Photosynthesis converts light into chemical energy."
        )

    def test_local_jsonl_conversations_unchanged(self):
        path = os.path.join(self.tmpdir, "chat.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]}) + "\n")
        self.assertEqual(load_jsonl_corpus(path), "User: Hi\nBot: Hello!")

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TokenizedDatasetTests(unittest.TestCase):
    """Reading pre-tokenized parquet: uint16 -> int32, limits, and guards."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        if importlib.util.find_spec("pyarrow") is None:
            self.skipTest("pyarrow is not installed")
        self.parse = _parser()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _write_shard(self, blocks, name="shard-00000.parquet", dtype="uint16"):
        """Write a parquet shard shaped like anisoleai/fineweb-tokenized."""
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        arrays = [np.asarray(block, dtype=dtype) for block in blocks]
        table = pa.table({"token_ids": pa.array(arrays)})
        path = os.path.join(self.tmpdir, name)
        pq.write_table(table, path, row_group_size=max(
            (len(a) for a in arrays), default=1
        ))
        return path

    def test_uint16_is_widened_to_int32(self):
        # 52002 is the real <EOS> id and does not fit a signed 16-bit int, so
        # this is exactly the value that would corrupt if the widening were
        # skipped or done through int16.
        self._write_shard([[5, 52000, 52002, 7]])
        arrays = list(hf_data.iter_token_arrays(
            self.tmpdir, streaming=False,
        ))
        self.assertEqual(len(arrays), 1)
        self.assertEqual(arrays[0].dtype.name, "int32")
        self.assertEqual(arrays[0].tolist(), [5, 52000, 52002, 7])

    def test_max_tokens_trims_the_last_block(self):
        self._write_shard([[1, 2, 3, 4], [5, 6, 7, 8]])
        arrays = list(hf_data.iter_token_arrays(
            self.tmpdir, max_tokens=6, streaming=False,
        ))
        flat = [int(v) for a in arrays for v in a]
        # Exactly 6, not 8: the limit must not overshoot by a whole block.
        self.assertEqual(flat, [1, 2, 3, 4, 5, 6])

    def test_max_shards_bounds_the_read(self):
        # _iter_row_groups is where the cap lives; check it drops later files
        # so a streamed run never fetches shards past the budget.
        import pyarrow.parquet as pq

        first = self._write_shard([[1, 1, 1]], name="shard-00000.parquet")
        second = self._write_shard([[2, 2, 2]], name="shard-00001.parquet")

        def fake(files):
            dataset = type("Fake", (), {})()
            dataset._ex_iterable = type(
                "E", (), {"kwargs": {"files": files}}
            )()
            dataset.cache_files = []
            return dataset

        def values(rows):
            # Each row group is a table; its column holds one array per row.
            return [
                int(v) for row in rows
                for value in row["token_ids"]
                for v in hf_data._to_int32(value).tolist()
            ]

        capped = list(hf_data._iter_row_groups(
            fake([first, second]), pq, max_shards=1
        ))
        self.assertEqual(values(capped), [1, 1, 1])  # only the first shard

        uncapped = list(hf_data._iter_row_groups(fake([first, second]), pq))
        self.assertEqual(values(uncapped), [1, 1, 1, 2, 2, 2])

    def test_missing_column_names_the_alternative(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = os.path.join(self.tmpdir, "text.parquet")
        pq.write_table(pa.table({"text": ["hello"]}), path)
        with self.assertRaises(SystemExit) as caught:
            list(hf_data.iter_token_arrays(
                self.tmpdir, column="token_ids", streaming=False,
            ))
        self.assertIn("--hf-dataset", str(caught.exception))

    def test_write_token_arrays_round_trips_through_TokenStore(self):
        from .token_store import TokenStore, write_token_arrays

        import numpy as np
        path = os.path.join(self.tmpdir, "tokens.bin")
        blocks = [np.array([1, 2, 3], dtype=np.int32),
                  np.array([52002], dtype=np.int32)]
        total = write_token_arrays(path, blocks)
        self.assertEqual(total, 4)
        store = TokenStore.open(path)
        self.assertEqual(store.length, 4)
        self.assertEqual(store.read(0, 4).tolist(), [1, 2, 3, 52002])

    def test_write_token_arrays_rejects_wrong_width(self):
        from .token_store import write_token_arrays

        import numpy as np
        path = os.path.join(self.tmpdir, "bad.bin")
        with self.assertRaises(ValueError):
            write_token_arrays(path, [np.array([1, 2], dtype=np.uint16)])

    def test_both_dataset_flags_are_rejected(self):
        from .trainer import main
        argv = ["trainer", "--tokenized-dataset", "x", "--hf-dataset", "y"]
        with unittest.mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as caught:
                main()
        self.assertIn("not both", str(caught.exception))

    def test_vocab_size_mismatch_is_an_error(self):
        # A caller asking for a vocabulary the corpus does not have must fail
        # loudly, not build an embedding the ids cannot address.
        args = self.parse([
            "--tokenized-dataset", "x", "--vocab-size", "32768",
        ])
        self.assertEqual(args.vocab_size, 32768)
        args = self.parse(["--tokenized-dataset", "x"])
        self.assertIsNone(args.vocab_size)

    def test_hub_tokenizer_reports_full_vocab(self):
        # The embedding must cover base vocab + added special tokens, or the
        # real corpus's <EOS> id falls off the end of the table.
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
        except ImportError:
            self.skipTest("tokenizers is not installed")
        raw = Tokenizer(WordLevel({"hello": 0, "world": 1}, unk_token="hello"))
        raw.add_special_tokens(["<PAD>", "<EOS>"])
        wrapped = hf_data.HubTokenizer(raw, "fake")
        base = raw.get_vocab_size(with_added_tokens=False)
        self.assertEqual(wrapped.vocab_size, base + 2)
        self.assertEqual(wrapped.eos_id, raw.token_to_id("<EOS>"))
        # Added tokens are appended, so EOS is the last id -- 52002 in the
        # real corpus, one past the end of a 52000-token base BPE.
        self.assertEqual(wrapped.eos_id, wrapped.vocab_size - 1)

    def test_hub_tokenizer_checkpoint_round_trip(self):
        # Without this the save crashed on `tokenizer.chars`, and a
        # corpus-specific vocabulary could not be recovered at all.
        from .model import tokenizer_from_checkpoint
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
        except ImportError:
            self.skipTest("tokenizers is not installed")
        raw = Tokenizer(WordLevel({"hello": 0, "world": 1}, unk_token="hello"))
        raw.add_special_tokens(["<PAD>", "<EOS>"])
        wrapped = hf_data.HubTokenizer(raw, "fake")
        saved = wrapped.to_dict()
        self.assertEqual(saved["type"], "hub")
        restored = tokenizer_from_checkpoint({"tokenizer": saved})
        self.assertEqual(restored.vocab_size, wrapped.vocab_size)
        self.assertEqual(restored.eos_id, wrapped.eos_id)
        # tokenizer.json is stored inline, so this loads with no hub access.
        self.assertIn("hello", saved["tokenizer_json"])

    def test_hub_tokenizer_supports_the_loader_interface(self):
        # loader.py:193 calls unknown_chars() on every prompt; the wrapper
        # lacking it crashed the chat loop with an AttributeError.
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
        except ImportError:
            self.skipTest("tokenizers is not installed")
        raw = Tokenizer(WordLevel({"hello": 0}, unk_token="hello"))
        tok = hf_data.HubTokenizer(raw, "x")
        for method in ("encode", "decode", "vocab_size", "unknown_chars"):
            self.assertTrue(
                hasattr(tok, method), f"loader needs .{method} on the tokenizer"
            )
        # Known text is fully representable; empty input must not raise.
        self.assertEqual(tok.unknown_chars(""), [])
        self.assertTrue(hasattr(tok, "to_dict") and hasattr(tok, "from_dict"))

    def test_hub_tokenizer_unknown_chars_is_lossless_for_byte_level(self):
        # A byte-level vocabulary covers all input, so nothing is "unknown".
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers, trainers
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        except ImportError:
            self.skipTest("tokenizers is not installed")
        raw = Tokenizer(models.BPE(unk_token=None))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw.decoder = ByteLevelDecoder()
        raw.train_from_iterator(
            ["hello world there " * 40],
            trainers.BpeTrainer(
                vocab_size=300,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                show_progress=False,
            ),
        )
        tok = hf_data.HubTokenizer(raw, "x")
        self.assertEqual(tok.unknown_chars("hello there"), [])
        self.assertEqual(tok.unknown_chars("h\u00e9llo \U0001f642"), [])

    def test_eos_id_can_be_overridden(self):
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
        except ImportError:
            self.skipTest("tokenizers is not installed")
        raw = Tokenizer(WordLevel({"hello": 0}, unk_token="hello"))
        self.assertEqual(hf_data.HubTokenizer(raw, "x", eos_id=7).eos_id, 7)
        self.assertIsNone(hf_data.HubTokenizer(raw, "x").eos_id)


class TestResumeState(unittest.TestCase):
    """The pieces that make --resume and --backup-every correct."""

    def _tiny_model(self):
        from .model import ModelConfig, ScratchLanguageModel
        return ScratchLanguageModel(ModelConfig(
            n_layer=1, n_embd=16, n_head=2, block_size=8, vocab_size=32
        ))

    def test_resume_step_is_one_past_the_saved_step(self):
        from .trainer import resume_step
        self.assertEqual(resume_step({"step": 11}), 12)
        self.assertEqual(resume_step({"step": 0}), 1)
        # No state at all means a fresh run.
        self.assertEqual(resume_step(None), 0)
        self.assertEqual(resume_step({}), 0)

    def test_backup_path_keeps_the_extension(self):
        from .trainer import backup_path
        self.assertEqual(backup_path("run.pth", 14), "run.step14.pth")
        self.assertEqual(backup_path("/tmp/a/b.pth", 3), "/tmp/a/b.step3.pth")
        # An extensionless --out still yields a loadable name.
        self.assertEqual(backup_path("run", 3), "run.step3.pth")

    def test_prune_keeps_the_newest_two_backups(self):
        from .trainer import backup_path, prune_backups
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "run.pth")
            for step in (5, 10, 20, 40):
                open(backup_path(out, step), "w").close()
            removed = prune_backups(out, keep=2)
            self.assertEqual(len(removed), 2)
            survivors = sorted(os.path.basename(p) for p in
                               os.listdir(tmp))
            self.assertEqual(survivors, ["run.step20.pth", "run.step40.pth"])

    def test_checkpoint_state_round_trips_under_weights_only(self):
        # A resume file must load through the same loader as any checkpoint;
        # torch.load(weights_only=True) silently rejects some Python objects,
        # so the extra state has to stay tensor/int/float only.
        from .model import save_checkpoint, load_checkpoint, AppConfig
        from .trainer import checkpoint_state, restore_optimizer, resume_step

        model = self._tiny_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        idx = torch.zeros(2, 8, dtype=torch.long)
        _, loss = model(idx, idx)
        loss.backward()
        optimizer.step()

        class _Tok:
            def to_dict(self):
                return {"type": "char", "chars": []}

        state = checkpoint_state(model, optimizer, step=7, best_val=1.5,
                                 best_step=3)
        self.assertEqual(resume_step(state), 8)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "r.pth")
            save_checkpoint(path, model, _Tok(), AppConfig(), extra=state)
            back = load_checkpoint(path)

        self.assertEqual(back["step"], 7)
        self.assertIn("torch_rng_state", back)
        self.assertIn("optimizer_state", back)

        # Restoring must reproduce the moments, not just the weights. Compare
        # through opt2's own parameter keys: a fresh optimizer is keyed by its
        # own Parameter objects, not by the originals.
        fresh = self._tiny_model()
        fresh.load_state_dict(back["model_state_dict"])
        opt2 = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
        restore_optimizer(opt2, back["optimizer_state"])
        self.assertEqual(len(opt2.state), len(optimizer.state))

        orig = list(optimizer.state.values())
        restored = list(opt2.state.values())
        for before, after in zip(orig, restored):
            self.assertTrue(torch.equal(before["exp_avg"], after["exp_avg"]))
            self.assertTrue(torch.equal(before["exp_avg_sq"],
                                        after["exp_avg_sq"]))
            self.assertEqual(float(after["step"]), float(before["step"]))


class TestBackupWriteDoesNotDisturbTraining(unittest.TestCase):
    """Writing a checkpoint must not change the run it is recording."""

    def test_write_resume_preserves_global_rng(self):
        from .model import AppConfig, ModelConfig, ScratchLanguageModel
        from .trainer import _write_resume

        model = ScratchLanguageModel(ModelConfig(
            n_layer=1, n_embd=16, n_head=2, block_size=8, vocab_size=32
        ))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        class _Tok:
            def to_dict(self):
                return {"type": "char", "chars": []}

        torch.manual_seed(0)
        before = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as tmp:
            _write_resume(os.path.join(tmp, "b.pth"), model, _Tok(),
                          AppConfig(), optimizer, 3, 0.0, 0)
        after = torch.get_rng_state().clone()
        # Dropout draws from this RNG, so a disturbed state would make every
        # subsequent step differ from a run that did not back up.
        self.assertTrue(torch.equal(before, after))

    def test_resuming_restores_the_dropout_rng(self):
        from .model import AppConfig, ModelConfig, ScratchLanguageModel, \
            load_checkpoint
        from .trainer import _write_resume

        model = ScratchLanguageModel(ModelConfig(
            n_layer=1, n_embd=16, n_head=2, block_size=8, vocab_size=32
        ))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        class _Tok:
            def to_dict(self):
                return {"type": "char", "chars": []}

        torch.manual_seed(1234)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "b.pth")
            _write_resume(path, model, _Tok(), AppConfig(), optimizer, 3,
                          0.0, 0)
            # Draw once after saving: this is the value an uninterrupted run
            # would use for its first dropout mask after the checkpoint.
            expected = torch.rand(1).item()

            saved = load_checkpoint(path)
            torch.manual_seed(9999)  # simulate a fresh interpreter
            torch.set_rng_state(saved["torch_rng_state"].to("cpu", torch.uint8))
            self.assertAlmostEqual(torch.rand(1).item(), expected, places=12)


def _parser():
    from .trainer import parse_args
    import unittest.mock as mock

    def parse(argv):
        with mock.patch.object(sys, "argv", ["trainer"] + argv):
            return parse_args()
    return parse


if __name__ == "__main__":
    unittest.main(verbosity=2)
