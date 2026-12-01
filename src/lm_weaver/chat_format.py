"""Chat templates: the exact text a chat-tuned model sees.

A base model learns "continue this text". A chat model needs to learn
"continue this *conversation*, in the assistant's voice" -- which only works if
turns are delimited by markers that never appear inside normal text, and if
generation stops at the marker that ends the assistant's turn.

This module owns three things and nothing else:

  * `CONVERSATION_START` / `CONVERSATION_END` -- document delimiters,
  * the ChatML-style turn markers ``<|user|>`` / ``<|assistant|>`` /
    ``<|system|>``, and
  * `render_conversation`, which turns a list of turns into the exact string.

Why ChatML (`<|user|>` style) rather than ``User:`` / ``Bot:``: the old format
is ambiguous. A user can literally type "Bot:" and the model cannot tell a real
turn boundary from text, so it learns to narrate the next turn. Angle-bracket
markers are (a) never produced by the tokenizer from ordinary text once they
are registered as special tokens, and (b) a single token each, so the model
spends no context on spelling them.

The format also carries the *base* model: `render_base_text` renders the same
conversations without special tokens, so a base model can be pretrained on
"maximum knowledge but no more than an advanced autocomplete" and then be
fine-tuned into chat by switching one flag.
"""
import re

# Document delimiters. A conversation is wrapped in these so the model can tell
# where one ends and the next begins once examples are concatenated.
CONVERSATION_START = "<|conv_start|>"
CONVERSATION_END = "<|conv_end|>"

USER_MARKER = "<|user|>"
ASSISTANT_MARKER = "<|assistant|>"
SYSTEM_MARKER = "<|system|>"

# Reasoning traces sit between these, so a chat answer and a reasoning answer
# are the same template with an optional block filled in.
THINK_START = "<|think|>"
THINK_END = "<|/think|>"

# Every marker above, in a fixed order: the order defines the token ids, so it
# must never be reordered once checkpoints exist.
SPECIAL_TOKENS = (
    CONVERSATION_START,
    CONVERSATION_END,
    SYSTEM_MARKER,
    USER_MARKER,
    ASSISTANT_MARKER,
    THINK_START,
    THINK_END,
)

# Role names accepted when converting datasets into turns.
_ROLE_ALIASES = {
    "user": "user", "human": "user", "prompter": "user", "question": "user",
    "assistant": "assistant", "bot": "assistant", "gpt": "assistant",
    "ai": "assistant", "answer": "assistant",
    "system": "system", "developer": "system", "instruction": "system",
}


def normalise_role(role):
    """Map a dataset's role spelling onto user / assistant / system."""
    key = str(role or "").strip().lower()
    return _ROLE_ALIASES.get(key)


def render_conversation(turns, reasoning=None):
    """Render turns into one training string.

    `turns` is a sequence of ``(role, content)`` pairs. `reasoning` is an
    optional mapping from turn index to the reasoning text that preceded that
    assistant answer, which is emitted inside a think block.

    The string ends with CONVERSATION_END, the document delimiter. Training
    text is just a concatenation of whole conversations, so the model always
    sees where one finished.
    """
    reasoning = reasoning or {}
    parts = [CONVERSATION_START]
    for index, (role, content) in enumerate(turns):
        text = "" if content is None else str(content).strip()
        if role == "system":
            parts.append(f"{SYSTEM_MARKER}{text}")
        elif role == "user":
            parts.append(f"{USER_MARKER}{text}")
        else:
            if index in reasoning and reasoning[index]:
                parts.append(f"{THINK_START}{str(reasoning[index]).strip()}{THINK_END}")
            parts.append(f"{ASSISTANT_MARKER}{text}")
    parts.append(CONVERSATION_END)
    return "\n".join(parts)


def render_prompt(turns, reasoning=None, think=False):
    """Render turns as a prompt for generation: ends open, ready for a reply.

    This is the same conversation with the assistant's final answer left off and
    no closing delimiter, i.e. exactly the state the model was trained to answer
    from. Every prior turn keeps its own marker, so a multi-turn history reads
    identically to training data. Generation stops at CONVERSATION_END or at the
    next USER_MARKER.

    `think=True` opens a reasoning block instead of the answer, for a model
    fine-tuned with --reasoning. That is the whole point: a reasoning model was
    trained to go ``<|think|>working<|/think|>`` *then* answer, so prompting it
    straight at the answer asks it to continue from a state it has never seen.
    Measured on a small reasoning checkpoint, that produced scrambled output
    ("2" then "plus 5 is 8") while the same model given the think marker
    reproduced its trace exactly.
    """
    reasoning = reasoning or {}
    parts = [CONVERSATION_START]
    for index, (role, content) in enumerate(turns):
        text = "" if content is None else str(content).strip()
        if role == "system":
            parts.append(f"{SYSTEM_MARKER}{text}")
        elif role == "assistant":
            # Previous replies stay labelled as the assistant's, otherwise the
            # model sees its own answer attributed to the user.
            if index in reasoning and reasoning[index]:
                parts.append(f"{THINK_START}{str(reasoning[index]).strip()}{THINK_END}")
            parts.append(f"{ASSISTANT_MARKER}{text}")
        else:
            parts.append(f"{USER_MARKER}{text}")
    parts.append(THINK_START if think else ASSISTANT_MARKER)
    return "\n".join(parts)


# A reasoning trace in text form: anything inside these is reasoning, the rest
# is the answer.
_THINK_BLOCK = re.compile(
    r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL | re.IGNORECASE
)
# Plain-text reasoning conventions, including the "####" final-answer separator
# used by GSM8K-style datasets: everything before it is the working, everything
# after is the answer.
_ANSWER_SEPARATORS = ("\n####", "####", "\n\nFinal answer:", "\n\nAnswer:")
REASONING_PREFIXES = ("<<reasoning>>", "Reasoning:", "Thought:", "Analysis:")


def split_reasoning(content, prefer_reasoning=True):
    """Separate a reasoning trace from the final answer in one string.

    Returns ``(reasoning, answer)``. When there is no recognisable trace the
    reasoning is "" and the answer is `content` unchanged -- so this is safe to
    apply to ordinary chat data, which is what lets one converter handle both
    plain chat and reasoning data.

    Recognised conventions, in order:
      * ``<|think|>...<|/think|>`` (this package's own form),
      * ``<<reasoning>>`` / ``Reasoning:`` / ``Thought:`` / ``Analysis:``
        prefixes,
      * a ``####`` (or "Final answer:") separator, as used by GSM8K-style
        datasets, where everything before it is working.

    `prefer_reasoning=False` keeps the reasoning text in the answer instead,
    which is what "train on full solutions" means for a base model.
    """
    if not content:
        return "", ""
    text = str(content)
    match = _THINK_BLOCK.search(text)
    if match:
        reasoning = match.group(1).strip()
        answer = (text[: match.start()] + text[match.end():]).strip()
        if not prefer_reasoning:
            return "", (reasoning + "\n" + answer).strip()
        return reasoning, answer

    for separator in _ANSWER_SEPARATORS:
        if separator in text:
            head, tail = text.split(separator, 1)
            if head.strip() and tail.strip():
                if not prefer_reasoning:
                    return "", (head.strip() + "\n" + tail.strip())
                return head.strip(), tail.strip()

    stripped = text.lstrip()
    for prefix in REASONING_PREFIXES:
        if stripped.startswith(prefix):
            body = stripped[len(prefix):].strip()
            if not body:
                return "", ""
            for separator in _ANSWER_SEPARATORS:
                if separator in body:
                    head, tail = body.split(separator, 1)
                    if not prefer_reasoning:
                        return "", (head.strip() + "\n" + tail.strip())
                    return head.strip(), tail.strip()
            # Prefix but no answer separator: the whole thing is reasoning and
            # there is no final answer to train on.
            return ("", body) if not prefer_reasoning else (body, "")

    return "", text.strip()


def render_base_text(turns):
    """Render turns the way the *base* model sees them.

    The base model is an autocomplete over mixed text, so it gets the same
    conversation with no angle-bracket tokens -- just a readable transcript.
    Pretraining and fine-tuning then agree on the content, and only the
    delimiters change between the two stages.
    """
    lines = []
    for role, content in turns:
        text = "" if content is None else str(content).strip()
        if role == "system":
            lines.append(f"System: {text}")
        elif role == "user":
            lines.append(f"User: {text}")
        else:
            lines.append(f"Bot: {text}")
    return "\n".join(lines)

    """Render turns the way the *base* model sees them.

    The base model is an autocomplete over mixed text, so it gets the same
    conversation with no angle-bracket tokens -- just a readable transcript.
    Pretraining and fine-tuning then agree on the content, and only the
    delimiters change between the two stages.
    """
    lines = []
    for role, content in turns:
        text = "" if content is None else str(content).strip()
        if role == "system":
            lines.append(f"System: {text}")
        elif role == "user":
            lines.append(f"User: {text}")
        else:
            lines.append(f"Bot: {text}")
    return "\n".join(lines)
