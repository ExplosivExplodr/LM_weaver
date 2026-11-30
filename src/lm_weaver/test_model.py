# Tests for the shared model definition. Runs with pytest or plain python3.
"""
    python3 -m pytest test_model.py -q
    python3 test_model.py
"""
import tempfile
import unittest

import torch
from torch.nn import functional as F

from . import hf_data
from .hf_data import example_to_text
from .model import (
    AppConfig,
    BPETokenizer,
    Block,
    CharTokenizer,
    ModelConfig,
    ScratchLanguageModel,
    load_checkpoint,
    save_checkpoint,
    tokenizer_from_checkpoint,
    transformer_flops_per_token,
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
        self.assertIsInstance(restored, BPETokenizer)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
