"""Run `dfq psaq`; kept so that `python scripts/psaq.py` works. See `dfq.cli`."""

import sys

from dfq.cli import main

if __name__ == "__main__":
    main(["psaq", *sys.argv[1:]])
