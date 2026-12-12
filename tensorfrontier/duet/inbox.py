"""Offline inbox simulation: receipts are persisted as JSON and drained later.

Endpoints may go offline after producing receipts.  An inbox stores sealed
receipts one JSON document per line, so the merger can recover them in any
delivery order, including duplicates, without either endpoint being present.
"""

import json
import os
import random

from .receipt import Receipt


class Inbox:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        open(path, "a").close()

    def post(self, receipt):
        with open(self.path, "a", encoding="ascii") as handle:
            handle.write(receipt.to_json() + "\n")

    def post_many(self, receipts):
        for receipt in receipts:
            self.post(receipt)

    def drain(self, *, shuffle=False, seed=None):
        with open(self.path, "r", encoding="ascii") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        if shuffle:
            random.Random(seed).shuffle(lines)
        return [Receipt.from_json(line) for line in lines]

    def drain_raw(self):
        with open(self.path, "r", encoding="ascii") as handle:
            return [json.loads(line) for line in handle if line.strip()]
