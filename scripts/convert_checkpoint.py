"""Run `dfq convert`; kept so that `python scripts/convert_checkpoint.py` works. See `dfq.cli`."""

import sys

from dfq.cli import main

if __name__ == "__main__":
    main(["convert", *sys.argv[1:]])
