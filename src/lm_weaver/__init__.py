"""lm-weaver: a small transformer language model, trained from scratch.

The network, its configuration and the tokenizer live in `model`. `trainer`
builds a base checkpoint, `finetune` turns one into a chat or reasoning model,
and `loader` chats with either; all of them share `model`, so a model trained
by one always loads in the other.

Large corpora are tokenized straight to disk (`token_store`) in parallel
(`parallel_encode`), so RAM does not grow with dataset size.

Pipeline:

    train     raw text          -> base model  ("advanced autocomplete")
    finetune  conversations     -> chat model  (ChatML template)
    finetune --reasoning        -> reasoning model (<|think|> traces)
"""
from .chat_format import (
    ASSISTANT_MARKER,
    SPECIAL_TOKENS,
    render_conversation,
    render_prompt,
    split_reasoning,
)
from .finetune import ChatTokenWrapper, expand_model
from .hf_data import example_to_document, example_to_text, load_document_corpus
from .model import (
    AppConfig,
    BPETokenizer,
    CharTokenizer,
    ModelConfig,
    ScratchLanguageModel,
    TiktokenBPETokenizer,
    load_checkpoint,
    save_checkpoint,
    tokenizer_from_checkpoint,
)
from .parallel_encode import encode_parallel, split_text
from .token_store import TokenStore, write_tokens

__all__ = [
    "ASSISTANT_MARKER",
    "AppConfig",
    "BPETokenizer",
    "CharTokenizer",
    "ChatTokenWrapper",
    "ModelConfig",
    "SPECIAL_TOKENS",
    "ScratchLanguageModel",
    "TiktokenBPETokenizer",
    "TokenStore",
    "encode_parallel",
    "example_to_document",
    "example_to_text",
    "expand_model",
    "load_checkpoint",
    "load_document_corpus",
    "render_conversation",
    "render_prompt",
    "save_checkpoint",
    "split_reasoning",
    "split_text",
    "tokenizer_from_checkpoint",
    "write_tokens",
]

__version__ = "1.0.0"
