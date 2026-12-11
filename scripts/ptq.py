"""Run `dfq ptq`; kept so that `python scripts/ptq.py` works. See `dfq.cli`."""

import sys

from dfq.cli import main

if __name__ == "__main__":
    main(["ptq", *sys.argv[1:]])
