"""Command-line entry point for the correction delivery workflow.

Run from the project root::

    python3 -m tensorfrontier.correction_cli [--outdir DIR]

This thin module exists so the ``-m`` target is not itself imported by the
package ``__init__`` (which re-exports the correction API), avoiding the
runpy re-import warning.
"""

from __future__ import annotations

import sys

from .corrections import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
