"""Run `dfq generate`; kept so that `python scripts/generate.py` works. See `dfq.cli`."""

import sys

from dfq.cli import main

if __name__ == "__main__":
    main(["generate", *sys.argv[1:]])
