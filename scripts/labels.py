"""Run `dfq labels`; kept so that `python scripts/labels.py` works. See `dfq.cli`."""

import sys

from dfq.cli import main

if __name__ == "__main__":
    main(["labels", *sys.argv[1:]])
