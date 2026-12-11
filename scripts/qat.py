"""Run `dfq qat`; kept so that `python scripts/qat.py` works. See `dfq.cli`."""

import sys

from dfq.cli import main

if __name__ == "__main__":
    main(["qat", *sys.argv[1:]])
