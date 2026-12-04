# Imports the network from model.py, so any checkpoint written by trainer.py
# loads here regardless of the architecture it was trained with.
#
#   python3 loader.py                     # uses ./model.pth
#   python3 loader.py run_1.pth           # a specific checkpoint
#   python3 loader.py --temp 0.6 --top-k 20
#   python3 loader.py --prompt "User: Hi\nBot:"   # one-shot, no chat
import os
from argparse import ArgumentParser

import torch

from .model import (
    AppConfig,
    ModelConfig,
    ScratchLanguageModel,
    load_checkpoint,
    tokenizer_from_checkpoint,
)

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

# A reply ends at the blank line before the next turn, i.e. at "\n\nUser:".
# A bare blank line is NOT a turn boundary -- a prose model writes one between
# paragraphs, and generation already stops on STOP_ON via generate(stop_on=...).
STOP_ON = "\n\nUser:"


def parse_args():
    parser = ArgumentParser(description="Chat with a trained checkpoint.")
    parser.add_argument("checkpoint", nargs="?", default=None,
                        help="path to a .pth file (default: model.pth)")
    parser.add_argument("--prompt", default=None,
                        help="generate one reply for this prompt, then exit")
    parser.add_argument("--temp", type=float, dest="temperature",
                        help="0 = greedy (default: value saved in checkpoint)")
    parser.add_argument("--top-k", type=int, help="0 = disabled")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                        default="auto")
    parser.add_argument("--system", default=None,
                        help="system prompt (chat checkpoints only)")
    return parser.parse_args()


def find_checkpoint(explicit):
    """Resolve which file to load, with a helpful error if none exists."""
    if explicit:
        if not os.path.exists(explicit):
            raise SystemExit(f"ERROR: '{explicit}' not found.")
        return explicit
    for candidate in ("model.pth", "my_lm.pth"):
        if os.path.exists(candidate):
            return candidate
    found = sorted(f for f in os.listdir(".") if f.endswith(".pth"))
    if len(found) == 1:
        return found[0]
    hint = f" Available: {', '.join(found)}" if found else ""
    raise SystemExit(
        "ERROR: no checkpoint found.\n"
        "Train one first (python3 trainer.py) or pass a path explicitly." + hint
    )


def load_model(path, requested_device):
    # Rebuild the exact network from the checkpoint's saved config
    run_device = device if requested_device == "auto" else requested_device

    checkpoint = load_checkpoint(path, map_location="cpu")

    config = ModelConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_checkpoint(checkpoint)
    app_config = AppConfig.from_dict(checkpoint.get("app_config", {}))

    model = ScratchLanguageModel(config)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as error:
        raise SystemExit(f"ERROR: weights in '{path}' do not match its config.\n{error}")
    model = model.to(run_device).eval()
    return model, tokenizer, app_config, run_device


def reply(model, tokenizer, run_device, history, temperature, top_k, max_new):
    # Generate one bot turn for the given chat history
    prompt_ids = tokenizer.encode(history)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=run_device)
    # A chat checkpoint knows exactly which ids end a turn; stop on those.
    stop_ids = tokenizer.stop_ids() if hasattr(tokenizer, "stop_ids") else None
    out = model.generate(
        idx,
        max_new_tokens=max_new,
        temperature=temperature,
        top_k=top_k,
        stop_on=None if stop_ids else STOP_ON,
        tokenizer=tokenizer,
        stop_ids=stop_ids,
    )
    generated = tokenizer.decode(out[0, len(prompt_ids) :].tolist())

    if stop_ids:
        # Chat template. Generation already stopped on the marker, so no
        # guessing is needed here -- and nothing may be cut from the reply
        # itself, since a real answer can legitimately contain a blank line or
        # the word "User:".
        #
        # A reasoning model's reply is "trace<|/think|>\n<|assistant|>answer",
        # so its markers must survive to `split_trace`; only the document and
        # turn markers are removed here.
        from .chat_format import CONVERSATION_END, USER_MARKER

        for marker in (CONVERSATION_END, USER_MARKER):
            cut = generated.find(marker)
            if cut != -1:
                generated = generated[:cut]
        return generated.strip()

    # Legacy "User:/Bot:" format. Only "\n\nUser:" is a real turn boundary: a
    # blank line alone is not, and it is also what a prose model writes between
    # paragraphs. Cutting on TURN_BREAK ("\n\n") silently deleted every
    # paragraph after the first for document-pretrained models like
    # TinyStories -- the story still looked complete, so the loss went unseen.
    for marker in (STOP_ON, "User:"):
        stop = generated.find(marker)
        if stop != -1:
            generated = generated[:stop]
    return generated.strip("\n")


def chat_markers():
    """Every marker that must never appear in a displayed reply."""
    from .chat_format import SPECIAL_TOKENS

    return SPECIAL_TOKENS


def split_trace(text, tokenizer):
    """Split a reasoning model's output into (trace, answer).

    A reasoning reply looks like "working<|/think|>\\n<|assistant|>answer", so
    both markers are cut on. Returns ``(trace, answer)``; a reply with no trace
    returns ``("", text)`` so ordinary chat output passes through unchanged.
    """
    from .chat_format import ASSISTANT_MARKER, THINK_END

    trace = ""
    if THINK_END in text:
        trace, text = text.split(THINK_END, 1)
        trace = trace.strip()
    if ASSISTANT_MARKER in text:
        text = text.split(ASSISTANT_MARKER, 1)[1]
    return trace, text.strip()


def chat(model, tokenizer, run_device, temperature, top_k, max_new,
         system_prompt=None):
    size = sum(p.numel() for p in model.parameters())
    is_chat = hasattr(tokenizer, "stop_ids")
    think = bool(getattr(tokenizer, "reasoning", False))
    print(f"Chat Engine Active on Hardware: [{run_device.upper()}]")
    print(
        f"Model ready: {size:,} parameters, vocab={tokenizer.vocab_size}, "
        f"block_size={model.config.block_size}, "
        f"temp={temperature}, top_k={top_k or 'off'}, "
        f"template={'chat' if is_chat else 'plain'}"
        + (", reasoning" if think else "")
    )
    print("Type 'exit' or press Ctrl+D to end the session.\n")

    # Chat checkpoints get a real turn list, so the template can place the
    # markers exactly as during fine-tuning. A plain checkpoint keeps the old
    # "User: ... Bot:" string it was trained on.
    turns = []
    if system_prompt:
        turns.append(("system", system_prompt))
    history = ""
    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended")
            break
        if user_input.lower() in ("exit", "quit"):
            print("Session ended")
            break
        if not user_input.strip():
            continue

        unknown = tokenizer.unknown_chars(user_input)
        if unknown:
            print(f"(ignoring characters that the model was never trained on: {''.join(unknown)!r})")

        if is_chat:
            from .chat_format import render_prompt

            think = bool(getattr(tokenizer, "reasoning", False))
            turns.append(("user", user_input))
            # Keep the context bounded: only the tail fits in block_size.
            while len(turns) > 1 and len(
                render_prompt(turns, think=think)
            ) > 2 * model.config.block_size:
                # Drop the oldest exchange, never the system prompt.
                drop = 1 if turns[0][0] == "system" else 0
                del turns[drop:drop + 2]
            prompt = render_prompt(turns, think=think)
        else:
            # A base model is an autocomplete: it was trained on raw prose
            # (--pretrain adds no "User:"/"Bot:" prefixes), so the text is
            # continued verbatim. Wrapping it in dialogue scaffolding asks the
            # model to continue from a state it has never seen -- on a
            # TinyStories model that turns story prose into chat-flavoured
            # gibberish. Each turn appends, so the model keeps its own output.
            history += user_input if not history else "\n" + user_input
            prompt = history

        response = reply(
            model, tokenizer, run_device, prompt, temperature, top_k, max_new
        )
        if think:
            trace, response = split_trace(response, tokenizer)
            if trace:
                print(f"  [thinking] {trace}")
            print("Bot: ", end="")
        else:
            # Not "Bot:" -- a base model continues the text, it does not answer.
            print("...", end="")
        print(response or "(no reply)")
        if is_chat:
            # Store the answer only: the trace is regenerated per turn, and
            # keeping it would double the context cost for no benefit.
            turns.append(("assistant", response))
        else:
            # Only the tail fits in the model's context window anyway.
            history += response + "\n\n"
            history = history[-(2 * model.config.block_size) :]


def main():
    args = parse_args()
    path = find_checkpoint(args.checkpoint)
    model, tokenizer, app_config, run_device = load_model(path, args.device)

    # CLI flags win; otherwise use what the checkpoint was trained/saved with.
    temperature = (
        args.temperature if args.temperature is not None else app_config.temperature
    )
    top_k = args.top_k if args.top_k is not None else app_config.top_k
    max_new = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else app_config.max_new_tokens
    )

    if args.prompt is not None:
        prompt = args.prompt
        # A chat checkpoint must see its template, not a bare string.
        if hasattr(tokenizer, "stop_ids"):
            from .chat_format import render_prompt

            turns = []
            if args.system:
                turns.append(("system", args.system))
            turns.append(("user", prompt))
            prompt = render_prompt(
                turns, think=bool(getattr(tokenizer, "reasoning", False))
            )
        out = reply(
            model, tokenizer, run_device, prompt,
            temperature, top_k, max_new,
        )
        print(out)
        return

    chat(model, tokenizer, run_device, temperature, top_k, max_new,
         system_prompt=args.system)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSession ended")
        raise SystemExit(130)
    except ValueError as error:
        # Raised by ModelConfig validation when a checkpoint is malformed.
        raise SystemExit(f"CONFIG ERROR: {error}")
