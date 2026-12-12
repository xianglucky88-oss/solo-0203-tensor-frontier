"""Self-contained receipts handed back by each endpoint.

The merging party never holds original tensors, so every receipt carries
everything needed to place and verify the partial result: order id, sample id,
the exact split-axis range it covers, the input-version hashes the endpoint
saw, the output axis order/shape, and the finite payload itself.

Float payloads round-trip exactly via ``float.hex`` so a JSON inbox cannot
silently perturb subnormal values.  A seal covers every binding field.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field


def _encode_values(values):
    return [float(v).hex() for v in values]


def _decode_values(blob):
    return tuple(float.fromhex(v) for v in blob)


def _seal(fields):
    body = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Receipt:
    order_id: str
    sample_id: str
    endpoint: str
    # Half-open sub-range actually covered; may be finer than the order's
    # segment when the endpoint had to split to keep partial sums finite.
    coverage: tuple
    split_axis: str
    output_axes: tuple
    output_shape: tuple
    slice_versions: tuple
    shared_versions: tuple
    values: tuple
    peak_elements: int
    cap: int
    receipt_index: int
    seal: str = field(default="")

    def sealing_fields(self):
        return {
            "order_id": self.order_id,
            "sample_id": self.sample_id,
            "endpoint": self.endpoint,
            "coverage": list(self.coverage),
            "split_axis": self.split_axis,
            "output_axes": list(self.output_axes),
            "output_shape": list(self.output_shape),
            "slice_versions": list(self.slice_versions),
            "shared_versions": list(self.shared_versions),
            "values": _encode_values(self.values),
            "peak_elements": self.peak_elements,
            "cap": self.cap,
            "receipt_index": self.receipt_index,
        }

    def with_seal(self):
        seal = _seal(self.sealing_fields())
        return Receipt(
            self.order_id,
            self.sample_id,
            self.endpoint,
            self.coverage,
            self.split_axis,
            self.output_axes,
            self.output_shape,
            self.slice_versions,
            self.shared_versions,
            self.values,
            self.peak_elements,
            self.cap,
            self.receipt_index,
            seal,
        )

    def to_json(self):
        if not self.seal:
            raise ValueError("unsealed receipts cannot be exported")
        return json.dumps({"seal": self.seal, **self.sealing_fields()}, sort_keys=True)

    @classmethod
    def from_json(cls, text):
        blob = json.loads(text)
        seal = blob.pop("seal")
        receipt = cls(
            order_id=blob["order_id"],
            sample_id=blob["sample_id"],
            endpoint=blob["endpoint"],
            coverage=tuple(blob["coverage"]),
            split_axis=blob["split_axis"],
            output_axes=tuple(blob["output_axes"]),
            output_shape=tuple(blob["output_shape"]),
            slice_versions=tuple(blob["slice_versions"]),
            shared_versions=tuple(blob["shared_versions"]),
            values=_decode_values(blob["values"]),
            peak_elements=blob["peak_elements"],
            cap=blob["cap"],
            receipt_index=blob["receipt_index"],
            seal=seal,
        )
        if _seal(receipt.sealing_fields()) != seal:
            raise ValueError("receipt seal mismatch: payload was tampered with")
        if any(not math.isfinite(v) for v in receipt.values):
            raise ValueError("receipt payload must be finite")
        return receipt
