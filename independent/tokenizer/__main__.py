"""Count, encode or decode raw UTF-8 through stdin. No network access."""

import argparse
import json
import sys

from . import Chippytea


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["count", "encode", "decode", "spans", "prefix"]
    )
    parser.add_argument(
        "--budget", type=int, default=416, help="token budget for prefix mode"
    )
    args = parser.parse_args()
    t = Chippytea()
    s = sys.stdin.buffer.read().decode("utf-8")
    if args.mode == "decode":
        ids = json.loads(s)
        if not isinstance(ids, list) or any(
            type(i) is not int or i < 0 or i >= t.vocab_size for i in ids
        ):
            parser.error("expected a JSON array of valid IDs")
        sys.stdout.buffer.write(t.decode(ids).encode())
    elif args.mode == "prefix":
        _, prefix = t.prefix(s, args.budget)
        sys.stdout.buffer.write(prefix.encode())
    elif args.mode == "spans":
        print(json.dumps(list(t.spans(s))))
    elif args.mode == "encode":
        print(json.dumps(t.encode(s)))
    else:
        print(
            json.dumps(
                {
                    "bytes": len(s.encode()),
                    "tokens": len(t.encode(s)),
                    "vocab": t.vocab_size,
                    "sha256": t.sha256,
                }
            )
        )


if __name__ == "__main__":
    main()
