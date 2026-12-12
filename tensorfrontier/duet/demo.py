"""Smoke entry for the two-party segmented contraction workflow.

Run from the project root:

    python3 -m tensorfrontier.duet.demo

It drives both endpoints over two legal partitions, shuffles receipt delivery
order, merges without original tensors, and checks the result against the
centralized full contraction plus every failure-path guarantee.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tests_duet.acceptance import main as acceptance_main


def main():
    acceptance_main()
    print("duet workflow PASS")


if __name__ == "__main__":
    main()
