"""Run `dfq evaluate`; kept so that `python scripts/evaluate.py` works. See `dfq.cli`."""

import sys

from dfq.cli import main

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
