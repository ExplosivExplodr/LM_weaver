"""Entry point for `python3 -m lm_weaver`.

Defaults to the trainer; use `python3 -m lm_weaver train` or `... chat`.
"""
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    command = argv[0] if argv else "train"

    if command in ("-h", "--help"):
        print(
            "usage: python3 -m lm_weaver <train|finetune|chat> [options]\n\n"
            "  train     train a base model from text (python3 -m lm_weaver train --help)\n"
            "  finetune  turn a base model into a chat model (python3 -m lm_weaver finetune --help)\n"
            "  chat      chat with a checkpoint (python3 -m lm_weaver chat --help)\n\n"
            "Typical pipeline:\n"
            "  python3 -m lm_weaver train    --data wiki.txt --tokenizer bpe --preset base --out base.pth\n"
            "  python3 -m lm_weaver finetune base.pth --hf-dataset HuggingFaceTB/smoltalk --out chat.pth\n"
            "  python3 -m lm_weaver chat     chat.pth"
        )
        return 0

    if command == "train":
        from . import trainer as module
        sys.argv = ["trainer"] + argv[1:]
    elif command == "finetune":
        from . import finetune as module
        sys.argv = ["finetune"] + argv[1:]
        module.main()
        return 0
    elif command == "chat":
        from . import loader as module
        sys.argv = ["loader"] + argv[1:]
    else:
        print(
            f"Unknown command: {command!r}. Use 'train', 'finetune' or 'chat'.",
            file=sys.stderr,
        )
        return 2

    module.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
