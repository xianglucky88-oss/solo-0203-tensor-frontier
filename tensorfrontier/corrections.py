"""Delta-only additive correction delivery for labeled tensor network batches.

The previous batch delivery is represented by a :class:`HandoverArchive`
(geometry, published output values in output-axis order and digests of the
complete source batch retained by the receiver).  This round's stations only
submit sparse additive :class:`CorrectionReceipt` records targeting registered
``(input, coordinate)`` pairs.  The correction archive never carries the full
original inputs; its size is the number of bytes the receiver actually receives.

The pipeline validates receipts against the work order allowlist, deduplicates
resends by receipt identity, sums different stations' valid corrections that
target the same coordinate, and recomputes the centralized corrected result
through the public tensor-frontier execution path.  An independent subprocess
worker recomputes the result with the one-shot reference oracle and meters its
own peak resident bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .coordinates import indices
from .execute import run
from .network import compile
from .offset import position
from .runtime import bind
from .tensor import Tensor
from .correction_worker import run_acceptance_worker

ARCHIVE_FORMAT = "tensorfrontier.correction-archive/1"

#: Version stamps that mean "the edition is not finalized yet".
PENDING_VERSION_TOKENS = frozenset(
    {"", "pending", "tbd", "unset", "未定", "待定", "待确认"}
)

#: Numeric contract from the delivery specification.
DEFAULT_REL_TOL = 1e-9


class CorrectionError(ValueError):
    """Base class for correction delivery contract violations."""


class ArchiveFormatError(CorrectionError):
    """The received bytes are not a valid correction archive envelope."""


class WorkOrderError(CorrectionError):
    """A work order declaration is internally inconsistent."""


class SourceIntegrityError(CorrectionError):
    """The retained complete source batch does not match the handover digests."""


class WorkerAcceptanceError(CorrectionError):
    """The independent acceptance worker could not run or report."""


class OrderStatus:
    DELIVERED = "delivered"
    ARCHIVE_OVER_LIMIT = "archive_over_limit"
    RESIDENT_OVER_LIMIT = "worker_resident_over_limit"
    VERIFICATION_FAILED = "numeric_verification_failed"
    CONFLICT = "same_version_conflict"
    UNCONFIRMED = "pending_version"
    REJECTED = "invalid_corrections"
    DUPLICATE_ONLY = "duplicate_resend"
    MALFORMED = "malformed_archive"
    SOURCE_MISMATCH = "source_batch_mismatch"
    WORKER_ERROR = "acceptance_worker_error"


# ---------------------------------------------------------------------------
# Geometry and handover archive
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InputSpec:
    """One registered operand: stable id plus its named-axis geometry."""

    input_id: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.input_id, str) or not self.input_id:
            raise WorkOrderError("input_id must be a nonempty string")
        axes, shape = tuple(self.axes), tuple(self.shape)
        if len(axes) != len(shape) or any(
            not isinstance(a, str) or not a for a in axes
        ):
            raise WorkOrderError(f"invalid axes for input {self.input_id!r}")
        if len(set(axes)) != len(axes):
            raise WorkOrderError(f"axes must be unique for input {self.input_id!r}")
        if any(type(d) is not int or d < 1 for d in shape):
            raise WorkOrderError(f"shape extents must be positive ints for {self.input_id!r}")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "shape", shape)

    @property
    def slots(self) -> int:
        return math.prod(self.shape)

    def to_dict(self) -> dict[str, Any]:
        return {"input_id": self.input_id, "axes": list(self.axes), "shape": list(self.shape)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InputSpec":
        return cls(data["input_id"], tuple(data["axes"]), tuple(data["shape"]))


@dataclass(frozen=True)
class NetworkGeometry:
    """Geometry of a delivered batch, independent of its numerical payload."""

    inputs: tuple[InputSpec, ...]
    output: tuple[str, ...]

    def __post_init__(self) -> None:
        inputs = tuple(self.inputs)
        output = tuple(self.output)
        if not 1 <= len(inputs) <= 8:
            raise WorkOrderError("a batch contains between one and eight inputs")
        ids = [spec.input_id for spec in inputs]
        if len(set(ids)) != len(ids):
            raise WorkOrderError("input ids must be unique")
        sizes: dict[str, int] = {}
        for spec in inputs:
            for axis, extent in zip(spec.axes, spec.shape):
                if sizes.setdefault(axis, extent) != extent:
                    raise WorkOrderError(f"inconsistent extent of shared axis {axis!r}")
        if any(not isinstance(axis, str) or axis not in sizes for axis in output):
            raise WorkOrderError("output axes must be known labels")
        if len(set(output)) != len(output):
            raise WorkOrderError("output axes must be distinct")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "output", output)

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": [spec.to_dict() for spec in self.inputs],
            "output": list(self.output),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NetworkGeometry":
        return cls(
            tuple(InputSpec.from_dict(item) for item in data["inputs"]),
            tuple(data["output"]),
        )

    def sizes(self) -> dict[str, int]:
        sizes: dict[str, int] = {}
        for spec in self.inputs:
            for axis, extent in zip(spec.axes, spec.shape):
                sizes.setdefault(axis, extent)
        return sizes

    def output_shape(self) -> tuple[int, ...]:
        sizes = self.sizes()
        return tuple(sizes[axis] for axis in self.output)

    def output_coordinates(self) -> tuple[tuple[int, ...], ...]:
        return tuple(indices(self.sizes(), self.output))

    def input(self, input_id: str) -> InputSpec:
        for spec in self.inputs:
            if spec.input_id == input_id:
                return spec
        raise WorkOrderError(f"unknown input {input_id!r}")

    def index(self, input_id: str) -> int:
        for i, spec in enumerate(self.inputs):
            if spec.input_id == input_id:
                return i
        raise WorkOrderError(f"unknown input {input_id!r}")

    def tensors(self, values_by_id: Mapping[str, Sequence[float]]) -> tuple[Tensor, ...]:
        """Build dense tensors for the geometry from ``input_id -> values``."""
        tensors = []
        for spec in self.inputs:
            values = tuple(map(float, values_by_id[spec.input_id]))
            if len(values) != spec.slots:
                raise WorkOrderError(
                    f"payload for {spec.input_id!r} has {len(values)} values, "
                    f"expected {spec.slots}"
                )
            tensors.append(Tensor(spec.axes, spec.shape, values))
        return tuple(tensors)


def geometry_from_tensors(
    tensors: Sequence[Tensor],
    output: Sequence[str],
    input_ids: Sequence[str] | None = None,
) -> NetworkGeometry:
    """Extract a :class:`NetworkGeometry` from concrete dense tensors."""
    if input_ids is None:
        input_ids = [f"input-{i}" for i in range(len(tensors))]
    if len(input_ids) != len(tensors):
        raise WorkOrderError("one input id per tensor required")
    return NetworkGeometry(
        tuple(
            InputSpec(input_id, tensor.axes, tensor.shape)
            for input_id, tensor in zip(input_ids, tensors)
        ),
        tuple(output),
    )


def source_digest(tensor: Tensor) -> str:
    """Fingerprint a retained complete source without embedding its values."""
    digest = hashlib.sha256()
    digest.update("axes=".encode())
    digest.update(",".join(tensor.axes).encode("utf-8"))
    digest.update(b";shape=")
    digest.update(",".join(str(d) for d in tensor.shape).encode("ascii"))
    digest.update(b";values=")
    for value in tensor.values:
        digest.update(struct.pack(">d", float(value)))
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class HandoverArchive:
    """The previous version handover dossier the receiver already holds.

    It carries geometry, the previously published output values in declared
    output-axis order and digests of the complete source batch.  It deliberately
    does not contain the full original input payloads.
    """

    version: str
    order_id: str
    geometry: NetworkGeometry
    published_values: tuple[float, ...]
    source_digests: tuple[str, ...]
    plan_peak_slots: int = 0
    work: int = 0
    note: str = ""

    def __post_init__(self) -> None:
        values = tuple(map(float, self.published_values))
        digests = tuple(self.source_digests)
        if not self.version or not self.order_id:
            raise WorkOrderError("handover requires version and order_id")
        if len(values) != math.prod(self.geometry.output_shape()):
            raise WorkOrderError(
                "published_values length does not match the output axis shape"
            )
        if len(digests) != len(self.geometry.inputs):
            raise WorkOrderError("one source digest per input required")
        if any(not isinstance(d, str) or not d for d in digests):
            raise WorkOrderError("source digests must be nonempty strings")
        object.__setattr__(self, "published_values", values)
        object.__setattr__(self, "source_digests", digests)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "tensorfrontier.handover-archive/1",
            "version": self.version,
            "order_id": self.order_id,
            "geometry": self.geometry.to_dict(),
            "published_values": list(self.published_values),
            "source_digests": list(self.source_digests),
            "plan_peak_slots": self.plan_peak_slots,
            "work": self.work,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HandoverArchive":
        return cls(
            version=data["version"],
            order_id=data["order_id"],
            geometry=NetworkGeometry.from_dict(data["geometry"]),
            published_values=tuple(data["published_values"]),
            source_digests=tuple(data["source_digests"]),
            plan_peak_slots=int(data.get("plan_peak_slots", 0)),
            work=int(data.get("work", 0)),
            note=str(data.get("note", "")),
        )

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(self.canonical_bytes()).hexdigest()


def verify_source_digests(
    handover: HandoverArchive, sources: Sequence[Tensor]
) -> list[str]:
    """Return the input ids whose retained source does not match the handover."""
    mismatches: list[str] = []
    if len(sources) != len(handover.geometry.inputs):
        raise SourceIntegrityError("source batch cardinality differs from handover")
    for spec, tensor, expected in zip(
        handover.geometry.inputs, sources, handover.source_digests
    ):
        actual = source_digest(tensor)
        if actual != expected:
            mismatches.append(spec.input_id)
    return mismatches


# ---------------------------------------------------------------------------
# Receipts and work orders
# ---------------------------------------------------------------------------


def _coordinate_key(coordinate: Sequence[int]) -> tuple[int, ...]:
    coord = tuple(coordinate)
    if any(type(c) is not int for c in coord):
        raise CorrectionError("coordinates must be integer tuples")
    return coord


@dataclass(frozen=True)
class CorrectionReceipt:
    """One station's additive correction against one registered coordinate."""

    receipt_id: str
    station: str
    order_id: str
    input_id: str
    coordinate: tuple[int, ...]
    delta: float
    version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.receipt_id, str) or not self.receipt_id:
            raise CorrectionError("receipt_id required")
        if not isinstance(self.station, str) or not self.station:
            raise CorrectionError("station required")
        if not isinstance(self.order_id, str) or not self.order_id:
            raise CorrectionError("order_id required")
        if not isinstance(self.input_id, str) or not self.input_id:
            raise CorrectionError("input_id required")
        coord = _coordinate_key(self.coordinate)
        delta = float(self.delta)
        if not math.isfinite(delta):
            raise CorrectionError("correction delta must be finite")
        version = None if self.version is None else str(self.version)
        object.__setattr__(self, "coordinate", coord)
        object.__setattr__(self, "delta", delta)
        object.__setattr__(self, "version", version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "station": self.station,
            "order_id": self.order_id,
            "input_id": self.input_id,
            "coordinate": list(self.coordinate),
            "delta": self.delta,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CorrectionReceipt":
        return cls(
            receipt_id=data["receipt_id"],
            station=data["station"],
            order_id=data["order_id"],
            input_id=data["input_id"],
            coordinate=tuple(data["coordinate"]),
            delta=float(data["delta"]),
            version=data.get("version"),
        )

    def semantic_dict(self) -> dict[str, Any]:
        return self.to_dict()

    def payload_digest(self) -> str:
        return "sha256:" + hashlib.sha256(
            canonical_json_bytes(self.semantic_dict())
        ).hexdigest()


@dataclass(frozen=True)
class MandatorySingleInputLoad:
    """The feasible single-input load the first work order must support."""

    input_id: str
    coordinates: tuple[tuple[int, ...], ...]
    receipt_count: int
    archive_byte_limit: int
    worker_rss_limit: int
    description: str = "mandatory independently checkable single-input deliverable"
    #: Declared concrete archive payload size of this load (0 = measured at run).
    payload_bytes: int = 0

    def __post_init__(self) -> None:
        coords = tuple(_coordinate_key(c) for c in self.coordinates)
        if self.receipt_count < 1:
            raise WorkOrderError("mandatory load needs at least one receipt")
        if self.archive_byte_limit <= 0 or self.worker_rss_limit <= 0:
            raise WorkOrderError("mandatory load quotas must be positive")
        if type(self.payload_bytes) is not int or self.payload_bytes < 0:
            raise WorkOrderError("payload_bytes must be a nonnegative int")
        object.__setattr__(self, "coordinates", coords)


@dataclass(frozen=True)
class WorkOrder:
    """A correction work order with its allowlist and two byte quotas.

    ``allowed`` maps registered input ids to the exact coordinate tuples that
    may be corrected.  ``archive_byte_limit`` bounds the bytes actually received
    for the correction archive; ``worker_rss_limit`` bounds the independent
    acceptance worker's peak resident bytes.
    """

    order_id: str
    handover: HandoverArchive
    allowed: Mapping[str, frozenset[tuple[int, ...]]]
    archive_byte_limit: int
    worker_rss_limit: int
    target_version: str = "v1"
    publish_ndigits: int = 6
    slot_budget: int = 1_000_000
    name: str = ""
    mandatory_load: MandatorySingleInputLoad | None = None

    def __post_init__(self) -> None:
        if not self.order_id:
            raise WorkOrderError("order_id required")
        if type(self.archive_byte_limit) is not int or self.archive_byte_limit <= 0:
            raise WorkOrderError("archive_byte_limit must be a positive int")
        if type(self.worker_rss_limit) is not int or self.worker_rss_limit <= 0:
            raise WorkOrderError("worker_rss_limit must be a positive int")
        if type(self.publish_ndigits) is not int or not 0 <= self.publish_ndigits <= 15:
            raise WorkOrderError("publish_ndigits must be in [0, 15]")
        if type(self.slot_budget) is not int or self.slot_budget < 0:
            raise WorkOrderError("slot_budget must be a nonnegative int")
        normalized: dict[str, frozenset[tuple[int, ...]]] = {}
        for input_id, coordinates in self.allowed.items():
            spec = self.handover.geometry.input(input_id)
            coords = frozenset(_coordinate_key(c) for c in coordinates)
            for coord in coords:
                if len(coord) != len(spec.axes) or any(
                    type(c) is not int or not 0 <= c < extent
                    for c, extent in zip(coord, spec.shape)
                ):
                    raise WorkOrderError(
                        f"registered coordinate {coord!r} out of bounds for {input_id!r}"
                    )
            normalized[input_id] = coords
        object.__setattr__(self, "allowed", MappingProxyType(normalized))
        if self.mandatory_load is not None:
            load = self.mandatory_load
            if load.input_id not in normalized:
                raise WorkOrderError("mandatory load input is not registered")
            for coord in load.coordinates:
                if coord not in normalized[load.input_id]:
                    raise WorkOrderError("mandatory load coordinate is not registered")
            if load.archive_byte_limit != self.archive_byte_limit:
                raise WorkOrderError("mandatory load archive quota disagrees with order")
            if load.worker_rss_limit != self.worker_rss_limit:
                raise WorkOrderError("mandatory load worker quota disagrees with order")

    def allows(self, receipt: CorrectionReceipt) -> bool:
        coords = self.allowed.get(receipt.input_id)
        return coords is not None and receipt.coordinate in coords


# ---------------------------------------------------------------------------
# Canonical archive encoding and actual-byte reception
# ---------------------------------------------------------------------------


def canonical_json_bytes(value: Any) -> bytes:
    """Deterministic UTF-8 JSON used for archives, digests and worker jobs."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def encode_archive(order: WorkOrder, receipts: Sequence[CorrectionReceipt]) -> bytes:
    """Encode the delta-only correction archive handed to the receiver."""
    if not receipts:
        raise CorrectionError("correction archive must contain at least one receipt")
    envelope = {
        "format": ARCHIVE_FORMAT,
        "order_id": order.order_id,
        "base_version": order.handover.version,
        "target_version": order.target_version,
        "handover_digest": order.handover.digest(),
        "receipts": [receipt.to_dict() for receipt in receipts],
    }
    return canonical_json_bytes(envelope)


# Descriptive alias matching the delivery vocabulary.
build_correction_archive = encode_archive


@dataclass(frozen=True)
class ReceivedArchive:
    raw: bytes
    received_bytes: int
    envelope: dict[str, Any]
    receipts: tuple[CorrectionReceipt, ...]


class ArchiveReceiver:
    """Receives archive bytes and counts every byte the receiver actually gets."""

    def receive(self, raw: bytes) -> ReceivedArchive:
        if not isinstance(raw, (bytes, bytearray)):
            raise ArchiveFormatError("archive payload must be bytes")
        data = bytes(raw)
        try:
            envelope = json.loads(
                data.decode("utf-8"),
                parse_constant=lambda token: (_ for _ in ()).throw(
                    ArchiveFormatError(f"non-finite JSON constant {token}")
                ),
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArchiveFormatError(f"archive is not valid UTF-8 JSON: {exc}") from exc
        if not isinstance(envelope, dict) or envelope.get("format") != ARCHIVE_FORMAT:
            raise ArchiveFormatError("unrecognized correction archive format")
        raw_receipts = envelope.get("receipts")
        if not isinstance(raw_receipts, list) or not raw_receipts:
            raise ArchiveFormatError("archive must list at least one receipt")
        try:
            receipts = tuple(CorrectionReceipt.from_dict(item) for item in raw_receipts)
        except (KeyError, TypeError, CorrectionError) as exc:
            raise ArchiveFormatError(f"malformed receipt in archive: {exc}") from exc
        return ReceivedArchive(
            raw=data,
            received_bytes=len(data),
            envelope=envelope,
            receipts=receipts,
        )

    def receive_path(self, path: str | Path) -> ReceivedArchive:
        return self.receive(Path(path).read_bytes())


def receive_archive_bytes(raw: bytes) -> ReceivedArchive:
    return ArchiveReceiver().receive(raw)


# ---------------------------------------------------------------------------
# Idempotency ledger, classification and aggregation
# ---------------------------------------------------------------------------


class ReceiptLedger:
    """Tracks receipt identities across archives of one delivery campaign.

    Same id + same payload digest is a resend and counts once.  Same id with a
    different payload is a same-version identity conflict.
    """

    def __init__(self) -> None:
        self.digests: dict[str, str] = {}
        self.conflicted: set[str] = set()

    def observe(self, receipt: CorrectionReceipt) -> str:
        rid = receipt.receipt_id
        digest = receipt.payload_digest()
        if rid not in self.digests:
            self.digests[rid] = digest
            return "new"
        if self.digests[rid] == digest:
            return "duplicate"
        self.conflicted.add(rid)
        return "conflict"

    def is_conflicted(self, receipt_id: str) -> bool:
        return receipt_id in self.conflicted


def is_pending_version(version: str | None) -> bool:
    if version is None:
        return True
    return str(version).strip().lower() in PENDING_VERSION_TOKENS


def validate_receipt(order: WorkOrder, receipt: CorrectionReceipt) -> ReceiptIssue | None:
    if receipt.order_id != order.order_id:
        return ReceiptIssue(
            "order_mismatch", receipt.receipt_id, receipt.station,
            f"receipt belongs to {receipt.order_id!r} but order is {order.order_id!r}",
        )
    try:
        spec = order.handover.geometry.input(receipt.input_id)
    except WorkOrderError:
        return ReceiptIssue(
            "unknown_input", receipt.receipt_id, receipt.station,
            f"input {receipt.input_id!r} is not part of the handover geometry",
        )
    coord = receipt.coordinate
    if len(coord) != len(spec.axes) or any(
        type(c) is not int or not 0 <= c < extent
        for c, extent in zip(coord, spec.shape)
    ):
        return ReceiptIssue(
            "coordinate_out_of_bounds", receipt.receipt_id, receipt.station,
            f"coordinate {coord!r} is not a valid {spec.input_id} coordinate "
            f"for axes {spec.axes} shape {spec.shape}",
        )
    if not order.allows(receipt):
        return ReceiptIssue(
            "coordinate_not_registered", receipt.receipt_id, receipt.station,
            f"({receipt.input_id}, {coord!r}) is not among the registered "
            f"correctable coordinates of order {order.order_id!r}",
        )
    return None


@dataclass(frozen=True)
class ReceiptIssue:
    code: str
    receipt_id: str | None
    station: str | None
    detail: str


@dataclass(frozen=True)
class EffectiveCorrection:
    input_id: str
    coordinate: tuple[int, ...]
    delta: float
    receipt_ids: tuple[str, ...]
    stations: tuple[str, ...]


def aggregate_corrections(
    receipts: Sequence[CorrectionReceipt],
) -> dict[tuple[str, tuple[int, ...]], float]:
    """Sum additive deltas per target coordinate with exact-ish fsum."""
    buckets: dict[tuple[str, tuple[int, ...]], list[float]] = {}
    for receipt in receipts:
        key = (receipt.input_id, receipt.coordinate)
        buckets.setdefault(key, []).append(receipt.delta)
    return {key: math.fsum(deltas) for key, deltas in buckets.items()}


def effective_records(
    receipts: Sequence[CorrectionReceipt],
) -> tuple[EffectiveCorrection, ...]:
    grouped: dict[tuple[str, tuple[int, ...]], list[CorrectionReceipt]] = {}
    for receipt in receipts:
        grouped.setdefault((receipt.input_id, receipt.coordinate), []).append(receipt)
    records = []
    for (input_id, coordinate), group in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1])
    ):
        records.append(
            EffectiveCorrection(
                input_id=input_id,
                coordinate=coordinate,
                delta=math.fsum(r.delta for r in group),
                receipt_ids=tuple(r.receipt_id for r in group),
                stations=tuple(dict.fromkeys(r.station for r in group)),
            )
        )
    return tuple(records)


def apply_corrections(
    sources: Sequence[Tensor],
    geometry: NetworkGeometry,
    effective: Mapping[tuple[str, tuple[int, ...]], float],
) -> tuple[Tensor, ...]:
    """Return new dense tensors with the summed additive deltas applied."""
    if len(sources) != len(geometry.inputs):
        raise CorrectionError("source batch cardinality differs from geometry")
    corrected: list[Tensor] = []
    for spec, tensor in zip(geometry.inputs, sources):
        values = list(tensor.values)
        if tensor.axes != spec.axes or tensor.shape != spec.shape:
            raise CorrectionError(f"source tensor geometry differs for {spec.input_id}")
        for (input_id, coordinate), delta in effective.items():
            if input_id != spec.input_id:
                continue
            lookup = dict(zip(spec.axes, coordinate))
            flat = position(tensor, lookup)
            values[flat] = tensor.values[flat] + delta
        corrected.append(Tensor(spec.axes, spec.shape, tuple(values)))
    return tuple(corrected)


# ---------------------------------------------------------------------------
# Signed changes and numeric tolerance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChangeRecord:
    coordinate: tuple[int, ...]
    old_value: float
    new_value: float
    change: float
    rounded_old: float
    rounded_new: float
    rounded_equal: bool
    change_preserved: bool


def change_record(
    coordinate: Sequence[int], old_value: float, new_value: float, ndigits: int
) -> ChangeRecord:
    """Build one output-axis change record.

    The signed precise change is always ``new - old``; publication rounding is
    recorded separately so a change that rounds to the same published value is
    still retained with its sign.
    """
    old_value = float(old_value)
    new_value = float(new_value)
    change = new_value - old_value
    rounded_old = round(old_value, ndigits)
    rounded_new = round(new_value, ndigits)
    rounded_equal = rounded_old == rounded_new
    return ChangeRecord(
        coordinate=tuple(coordinate),
        old_value=old_value,
        new_value=new_value,
        change=change,
        rounded_old=float(rounded_old),
        rounded_new=float(rounded_new),
        rounded_equal=rounded_equal,
        change_preserved=rounded_equal and change != 0.0,
    )


def numeric_close(actual: float, expected: float, rel_tol: float = DEFAULT_REL_TOL) -> bool:
    """Tolerance contract: 1e-9 relative for normal nonzero values; one ULP for
    subnormal results; exact equality for an expected zero."""
    actual, expected = float(actual), float(expected)
    if math.isnan(actual) or math.isnan(expected):
        return False
    if expected == 0.0:
        return actual == 0.0
    if abs(expected) < sys_float_min_normal():
        return abs(actual - expected) <= math.ulp(expected)
    return abs(actual - expected) <= rel_tol * abs(expected)


def sys_float_min_normal() -> float:
    return sys.float_info.min


def values_match(
    actual: Sequence[float], expected: Sequence[float], rel_tol: float = DEFAULT_REL_TOL
) -> bool:
    if len(actual) != len(expected):
        return False
    return all(numeric_close(a, e, rel_tol) for a, e in zip(actual, expected))


def maximum_relative_error(
    actual: Sequence[float], expected: Sequence[float]
) -> float:
    worst = 0.0
    for a, e in zip(actual, expected):
        if e == 0.0:
            worst = max(worst, abs(a))
        elif abs(e) < sys_float_min_normal():
            worst = max(worst, abs(a - e) / math.ulp(e))
        else:
            worst = max(worst, abs(a - e) / abs(e))
    return worst


# ---------------------------------------------------------------------------
# Delivery and reports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LimitEvidence:
    kind: str
    measured: int
    limit: int
    excess: int
    basis: str


@dataclass(frozen=True)
class CorrectionDelivery:
    order_id: str
    version: str
    output_axes: tuple[str, ...]
    output_shape: tuple[int, ...]
    old_values: tuple[float, ...]
    new_values: tuple[float, ...]
    changes: tuple[float, ...]
    change_records: tuple[ChangeRecord, ...]
    effective: tuple[EffectiveCorrection, ...]
    applied_receipt_ids: tuple[str, ...]
    applied_stations: tuple[str, ...]
    resend_count: int
    archive_bytes: int
    worker_peak_rss_bytes: int
    numeric_verified: bool
    rel_tol: float
    parent_peak_slots: int
    parent_work: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "version": self.version,
            "output_axes": list(self.output_axes),
            "output_shape": list(self.output_shape),
            "old_values": list(self.old_values),
            "new_values": list(self.new_values),
            "changes": list(self.changes),
            "change_records": [
                {
                    "coordinate": list(r.coordinate),
                    "old_value": r.old_value,
                    "new_value": r.new_value,
                    "change": r.change,
                    "rounded_old": r.rounded_old,
                    "rounded_new": r.rounded_new,
                    "rounded_equal": r.rounded_equal,
                    "change_preserved": r.change_preserved,
                }
                for r in self.change_records
            ],
            "effective": [
                {
                    "input_id": e.input_id,
                    "coordinate": list(e.coordinate),
                    "delta": e.delta,
                    "receipt_ids": list(e.receipt_ids),
                    "stations": list(e.stations),
                }
                for e in self.effective
            ],
            "applied_receipt_ids": list(self.applied_receipt_ids),
            "applied_stations": list(self.applied_stations),
            "resend_count": self.resend_count,
            "archive_bytes": self.archive_bytes,
            "worker_peak_rss_bytes": self.worker_peak_rss_bytes,
            "numeric_verified": self.numeric_verified,
            "rel_tol": self.rel_tol,
            "parent_peak_slots": self.parent_peak_slots,
            "parent_work": self.parent_work,
        }


@dataclass(frozen=True)
class OrderReport:
    order_id: str
    status: str
    deliverable: bool
    received_bytes: int | None
    archive_digest: str | None
    sources_verified: bool
    counts: dict[str, int] = field(default_factory=dict)
    delivery: CorrectionDelivery | None = None
    archive_overrun: LimitEvidence | None = None
    resident_overrun: LimitEvidence | None = None
    conflicts: tuple[ReceiptIssue, ...] = ()
    pending: tuple[ReceiptIssue, ...] = ()
    rejected: tuple[ReceiptIssue, ...] = ()
    duplicates: tuple[ReceiptIssue, ...] = ()
    applicable: tuple[CorrectionReceipt, ...] = ()
    worker_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def build_delivery(
    order: WorkOrder,
    corrected_sources: Sequence[Tensor],
    effective: tuple[EffectiveCorrection, ...],
    applicable: Sequence[CorrectionReceipt],
    *,
    archive_bytes: int,
    worker_peak_rss_bytes: int,
    numeric_verified: bool,
    rel_tol: float = DEFAULT_REL_TOL,
) -> CorrectionDelivery:
    """Run the public execution path and assemble the ordered delivery."""
    geometry = order.handover.geometry
    network = compile(tuple(corrected_sources), geometry.output)
    executable = bind(network, order.slot_budget)
    result = run(network, executable)
    if result.tensor.axes != geometry.output:
        raise CorrectionError("executed output axis order does not match handover")
    new_values = tuple(result.tensor.values)
    old_values = tuple(order.handover.published_values)
    coordinates = geometry.output_coordinates()
    if len(new_values) != len(old_values) != len(coordinates):
        raise CorrectionError("output value/coordinate cardinality mismatch")
    records = tuple(
        change_record(coord, old, new, order.publish_ndigits)
        for coord, old, new in zip(coordinates, old_values, new_values)
    )
    stations = tuple(dict.fromkeys(r.station for r in applicable))
    return CorrectionDelivery(
        order_id=order.order_id,
        version=order.target_version,
        output_axes=geometry.output,
        output_shape=geometry.output_shape(),
        old_values=old_values,
        new_values=new_values,
        changes=tuple(r.change for r in records),
        change_records=records,
        effective=effective,
        applied_receipt_ids=tuple(r.receipt_id for r in applicable),
        applied_stations=stations,
        resend_count=0,
        archive_bytes=archive_bytes,
        worker_peak_rss_bytes=worker_peak_rss_bytes,
        numeric_verified=numeric_verified,
        rel_tol=rel_tol,
        parent_peak_slots=result.temporary_peak,
        parent_work=result.work,
    )


def build_worker_job(
    order: WorkOrder,
    sources: Sequence[Tensor],
    applicable: Sequence[CorrectionReceipt],
) -> dict[str, Any]:
    geometry = order.handover.geometry
    return {
        "job_kind": "tensorfrontier.correction-acceptance/1",
        "order_id": order.order_id,
        "geometry": geometry.to_dict(),
        "sources": [
            {
                "input_id": spec.input_id,
                "axes": list(tensor.axes),
                "shape": list(tensor.shape),
                "values": list(tensor.values),
            }
            for spec, tensor in zip(geometry.inputs, sources)
        ],
        "receipts": [receipt.to_dict() for receipt in applicable],
        "old_values": list(order.handover.published_values),
        "publish_ndigits": order.publish_ndigits,
        "rel_tol": DEFAULT_REL_TOL,
    }


def _issue(code: str, receipt: CorrectionReceipt | None, detail: str) -> ReceiptIssue:
    return ReceiptIssue(
        code=code,
        receipt_id=None if receipt is None else receipt.receipt_id,
        station=None if receipt is None else receipt.station,
        detail=detail,
    )


def process_order(
    order: WorkOrder,
    raw_archive: bytes,
    *,
    sources: Sequence[Tensor],
    ledger: ReceiptLedger | None = None,
    workdir: str | Path | None = None,
    run_worker: bool = True,
) -> OrderReport:
    """Receive one correction archive for one work order and produce its report."""
    ledger = ledger if ledger is not None else ReceiptLedger()
    receiver = ArchiveReceiver()

    try:
        received = receiver.receive(raw_archive)
    except ArchiveFormatError as exc:
        return OrderReport(
            order_id=order.order_id,
            status=OrderStatus.MALFORMED,
            deliverable=False,
            received_bytes=len(raw_archive) if isinstance(raw_archive, bytes) else None,
            archive_digest=None,
            sources_verified=False,
            counts={"receipts": 0},
            rejected=(_issue("malformed_archive", None, str(exc)),),
        )

    envelope = received.envelope
    archive_digest = "sha256:" + hashlib.sha256(received.raw).hexdigest()

    if envelope.get("order_id") != order.order_id:
        return OrderReport(
            order_id=order.order_id,
            status=OrderStatus.REJECTED,
            deliverable=False,
            received_bytes=received.received_bytes,
            archive_digest=archive_digest,
            sources_verified=False,
            rejected=(
                _issue(
                    "archive_order_mismatch",
                    None,
                    f"archive order {envelope.get('order_id')!r} != {order.order_id!r}",
                ),
            ),
            counts={"receipts": len(received.receipts)},
        )

    if envelope.get("handover_digest") != order.handover.digest():
        return OrderReport(
            order_id=order.order_id,
            status=OrderStatus.REJECTED,
            deliverable=False,
            received_bytes=received.received_bytes,
            archive_digest=archive_digest,
            sources_verified=False,
            rejected=(
                _issue(
                    "handover_digest_mismatch",
                    None,
                    "archive references a different previous-version handover archive",
                ),
            ),
            counts={"receipts": len(received.receipts)},
        )

    mismatched_sources = verify_source_digests(order.handover, sources)
    sources_verified = not mismatched_sources
    if not sources_verified:
        return OrderReport(
            order_id=order.order_id,
            status=OrderStatus.SOURCE_MISMATCH,
            deliverable=False,
            received_bytes=received.received_bytes,
            archive_digest=archive_digest,
            sources_verified=False,
            rejected=(
                _issue(
                    "source_digest_mismatch",
                    None,
                    f"retained complete sources differ from handover for inputs: "
                    f"{', '.join(mismatched_sources)}",
                ),
            ),
            counts={"receipts": len(received.receipts)},
        )

    # The byte quota is judged on the bytes the receiver actually received.
    if received.received_bytes > order.archive_byte_limit:
        evidence = LimitEvidence(
            kind="archive_bytes",
            measured=received.received_bytes,
            limit=order.archive_byte_limit,
            excess=received.received_bytes - order.archive_byte_limit,
            basis=(
                f"receiver counted {received.received_bytes} received archive bytes "
                f"(sha256={archive_digest}); registered cap is "
                f"{order.archive_byte_limit} bytes"
            ),
        )
        return OrderReport(
            order_id=order.order_id,
            status=OrderStatus.ARCHIVE_OVER_LIMIT,
            deliverable=False,
            received_bytes=received.received_bytes,
            archive_digest=archive_digest,
            sources_verified=True,
            archive_overrun=evidence,
            counts={"receipts": len(received.receipts), "archive_bytes": received.received_bytes},
        )

    # Identity accounting first so a divergent resend is a conflict, not a sum.
    observed: list[tuple[CorrectionReceipt, str]] = []
    for receipt in received.receipts:
        state = ledger.observe(receipt)
        observed.append((receipt, state))

    applicable: list[CorrectionReceipt] = []
    conflicts: list[ReceiptIssue] = []
    pending: list[ReceiptIssue] = []
    rejected: list[ReceiptIssue] = []
    duplicates: list[ReceiptIssue] = []
    reported_conflict_ids: set[str] = set()

    for receipt, state in observed:
        if ledger.is_conflicted(receipt.receipt_id):
            if receipt.receipt_id not in reported_conflict_ids:
                conflicts.append(
                    ReceiptIssue(
                        code="same_version_receipt_conflict",
                        receipt_id=receipt.receipt_id,
                        station=receipt.station,
                        detail=(
                            f"receipt id {receipt.receipt_id!r} was delivered with "
                            f"different payload digests in version {order.target_version!r}; "
                            "all copies excluded from aggregation"
                        ),
                    )
                )
                reported_conflict_ids.add(receipt.receipt_id)
            continue
        if state == "duplicate":
            duplicates.append(
                ReceiptIssue(
                    code="resend_counted_once",
                    receipt_id=receipt.receipt_id,
                    station=receipt.station,
                    detail="identical resubmission; identity already applied, counted once",
                )
            )
            continue
        problem = validate_receipt(order, receipt)
        if problem is not None:
            rejected.append(problem)
            continue
        if is_pending_version(receipt.version):
            pending.append(
                ReceiptIssue(
                    code="pending_version",
                    receipt_id=receipt.receipt_id,
                    station=receipt.station,
                    detail=f"version stamp {receipt.version!r} is not finalized; held separately",
                )
            )
            continue
        if receipt.version != order.target_version:
            conflicts.append(
                ReceiptIssue(
                    code="version_edition_mismatch",
                    receipt_id=receipt.receipt_id,
                    station=receipt.station,
                    detail=(
                        f"receipt stamps version {receipt.version!r} but order "
                        f"{order.order_id!r} targets {order.target_version!r}"
                    ),
                )
            )
            continue
        applicable.append(receipt)

    counts = {
        "receipts": len(received.receipts),
        "applicable": len(applicable),
        "duplicates": len(duplicates),
        "conflicts": len(conflicts),
        "pending": len(pending),
        "rejected": len(rejected),
        "archive_bytes": received.received_bytes,
    }

    if not applicable:
        if conflicts:
            status = OrderStatus.CONFLICT
        elif pending:
            status = OrderStatus.UNCONFIRMED
        elif duplicates and not rejected:
            status = OrderStatus.DUPLICATE_ONLY
        else:
            status = OrderStatus.REJECTED
        return OrderReport(
            order_id=order.order_id,
            status=status,
            deliverable=False,
            received_bytes=received.received_bytes,
            archive_digest=archive_digest,
            sources_verified=True,
            counts=counts,
            conflicts=tuple(conflicts),
            pending=tuple(pending),
            rejected=tuple(rejected),
            duplicates=tuple(duplicates),
            applicable=(),
        )

    effective = effective_records(applicable)
    effective_map = {
        (record.input_id, record.coordinate): record.delta for record in effective
    }
    corrected_sources = apply_corrections(sources, order.handover.geometry, effective_map)

    worker_peak = 0
    numeric_verified = False
    worker_error: str | None = None
    worker_data: dict[str, Any] | None = None
    if run_worker:
        job = build_worker_job(order, sources, applicable)
        try:
            worker_data = run_acceptance_worker(job, workdir=workdir)
        except WorkerAcceptanceError as exc:
            worker_error = str(exc)
        else:
            worker_peak = int(worker_data["peak_rss_bytes"])
            worker_new = tuple(map(float, worker_data["new_values"]))
            worker_changes = tuple(map(float, worker_data["changes"]))
            parent_preview = build_delivery(
                order,
                corrected_sources,
                effective,
                applicable,
                archive_bytes=received.received_bytes,
                worker_peak_rss_bytes=worker_peak,
                numeric_verified=False,
            )
            numeric_verified = values_match(
                parent_preview.new_values, worker_new, DEFAULT_REL_TOL
            ) and values_match(parent_preview.changes, worker_changes, DEFAULT_REL_TOL)

    delivery = build_delivery(
        order,
        corrected_sources,
        effective,
        applicable,
        archive_bytes=received.received_bytes,
        worker_peak_rss_bytes=worker_peak,
        numeric_verified=numeric_verified,
    )
    # resend_count is carried on the immutable delivery; rebuild with the tally.
    delivery = CorrectionDelivery(
        order_id=delivery.order_id,
        version=delivery.version,
        output_axes=delivery.output_axes,
        output_shape=delivery.output_shape,
        old_values=delivery.old_values,
        new_values=delivery.new_values,
        changes=delivery.changes,
        change_records=delivery.change_records,
        effective=delivery.effective,
        applied_receipt_ids=delivery.applied_receipt_ids,
        applied_stations=delivery.applied_stations,
        resend_count=len(duplicates),
        archive_bytes=delivery.archive_bytes,
        worker_peak_rss_bytes=delivery.worker_peak_rss_bytes,
        numeric_verified=numeric_verified,
        rel_tol=delivery.rel_tol,
        parent_peak_slots=delivery.parent_peak_slots,
        parent_work=delivery.parent_work,
    )

    resident_overrun: LimitEvidence | None = None
    if worker_data is not None and worker_peak > order.worker_rss_limit:
        resident_overrun = LimitEvidence(
            kind="worker_resident_bytes",
            measured=worker_peak,
            limit=order.worker_rss_limit,
            excess=worker_peak - order.worker_rss_limit,
            basis=(
                f"independent acceptance worker peak resident set measured "
                f"{worker_peak} bytes (ru_maxrss/VmHWM watermark); registered cap is "
                f"{order.worker_rss_limit} bytes"
            ),
        )

    if worker_error is not None:
        status = OrderStatus.WORKER_ERROR
        deliverable = False
    elif resident_overrun is not None:
        status = OrderStatus.RESIDENT_OVER_LIMIT
        deliverable = False
    elif run_worker and not numeric_verified:
        status = OrderStatus.VERIFICATION_FAILED
        deliverable = False
    else:
        status = OrderStatus.DELIVERED
        deliverable = True

    return OrderReport(
        order_id=order.order_id,
        status=status,
        deliverable=deliverable,
        received_bytes=received.received_bytes,
        archive_digest=archive_digest,
        sources_verified=True,
        counts=counts,
        delivery=delivery,
        resident_overrun=resident_overrun,
        conflicts=tuple(conflicts),
        pending=tuple(pending),
        rejected=tuple(rejected),
        duplicates=tuple(duplicates),
        applicable=tuple(applicable),
        worker_error=worker_error,
    )


# ---------------------------------------------------------------------------
# Batch and the two receipt distributions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CentralizedVerification:
    batch_id: str
    receipt_ids: tuple[str, ...]
    effective: tuple[EffectiveCorrection, ...]
    new_values: tuple[float, ...]
    changes: tuple[float, ...]
    change_records: tuple[ChangeRecord, ...]
    worker_peak_rss_bytes: int
    numeric_verified: bool
    worker_report: dict[str, Any]


@dataclass(frozen=True)
class BatchReport:
    batch_id: str
    reports: tuple[OrderReport, ...]
    ledger: ReceiptLedger
    centralized: CentralizedVerification | None = None

    def report(self, order_id: str) -> OrderReport:
        for report in self.reports:
            if report.order_id == order_id:
                return report
        raise KeyError(order_id)

    @property
    def delivered(self) -> tuple[OrderReport, ...]:
        return tuple(r for r in self.reports if r.status == OrderStatus.DELIVERED)

    def all_conflicts(self) -> tuple[ReceiptIssue, ...]:
        return tuple(issue for r in self.reports for issue in r.conflicts)

    def all_pending(self) -> tuple[ReceiptIssue, ...]:
        return tuple(issue for r in self.reports for issue in r.pending)


def verify_centralized(
    batch_id: str,
    order_template: WorkOrder,
    sources: Sequence[Tensor],
    receipts: Sequence[CorrectionReceipt],
    *,
    workdir: str | Path | None = None,
) -> CentralizedVerification:
    """Independent worker check of the merged corrections on one full source batch."""
    if not receipts:
        raise CorrectionError("cannot centralize an empty correction set")
    effective = effective_records(receipts)
    job = build_worker_job(order_template, sources, receipts)
    worker_data = run_acceptance_worker(job, workdir=workdir)
    new_values = tuple(map(float, worker_data["new_values"]))
    changes = tuple(map(float, worker_data["changes"]))
    coordinates = order_template.handover.geometry.output_coordinates()
    records = tuple(
        change_record(
            coord,
            old,
            new,
            order_template.publish_ndigits,
        )
        for coord, old, new in zip(
            coordinates, order_template.handover.published_values, new_values
        )
    )
    numeric_verified = values_match(
        changes, tuple(r.change for r in records), DEFAULT_REL_TOL
    ) and values_match(
        new_values,
        tuple(r.new_value for r in records),
        DEFAULT_REL_TOL,
    )
    return CentralizedVerification(
        batch_id=batch_id,
        receipt_ids=tuple(r.receipt_id for r in receipts),
        effective=effective,
        new_values=new_values,
        changes=changes,
        change_records=records,
        worker_peak_rss_bytes=int(worker_data["peak_rss_bytes"]),
        numeric_verified=numeric_verified,
        worker_report=worker_data,
    )


def process_batch(
    batch_id: str,
    entries: Sequence[tuple[WorkOrder, bytes]],
    *,
    sources: Sequence[Tensor],
    ledger: ReceiptLedger | None = None,
    workdir: str | Path | None = None,
    run_worker: bool = True,
    verify_central: bool = True,
) -> BatchReport:
    """Process a receipt distribution as several work orders sharing one ledger.

    Cross-order resends are deduplicated; all accepted receipts merge into the
    centralized corrected result checked by the independent worker against the
    same complete source batch.
    """
    if not entries:
        raise CorrectionError("batch requires at least one (order, archive) entry")
    ledger = ledger if ledger is not None else ReceiptLedger()
    reports = tuple(
        process_order(
            order,
            raw,
            sources=sources,
            ledger=ledger,
            workdir=workdir,
            run_worker=run_worker,
        )
        for order, raw in entries
    )

    merged: dict[str, CorrectionReceipt] = {}
    for report in reports:
        for receipt in report.applicable:
            merged.setdefault(receipt.receipt_id, receipt)

    centralized: CentralizedVerification | None = None
    if run_worker and verify_central and merged:
        template = entries[0][0]
        centralized = verify_centralized(
            batch_id,
            template,
            sources,
            tuple(merged.values()),
            workdir=workdir,
        )
    return BatchReport(
        batch_id=batch_id,
        reports=reports,
        ledger=ledger,
        centralized=centralized,
    )


# High-level convenience alias.
deliver_order = process_order

__all__ = [
    "ARCHIVE_FORMAT",
    "DEFAULT_REL_TOL",
    "PENDING_VERSION_TOKENS",
    "CorrectionError",
    "ArchiveFormatError",
    "WorkOrderError",
    "SourceIntegrityError",
    "WorkerAcceptanceError",
    "OrderStatus",
    "InputSpec",
    "NetworkGeometry",
    "HandoverArchive",
    "CorrectionReceipt",
    "MandatorySingleInputLoad",
    "WorkOrder",
    "ReceivedArchive",
    "ArchiveReceiver",
    "ReceiptLedger",
    "ReceiptIssue",
    "EffectiveCorrection",
    "ChangeRecord",
    "LimitEvidence",
    "CorrectionDelivery",
    "OrderReport",
    "CentralizedVerification",
    "BatchReport",
    "canonical_json_bytes",
    "encode_archive",
    "build_correction_archive",
    "receive_archive_bytes",
    "geometry_from_tensors",
    "source_digest",
    "verify_source_digests",
    "is_pending_version",
    "validate_receipt",
    "aggregate_corrections",
    "effective_records",
    "apply_corrections",
    "change_record",
    "numeric_close",
    "values_match",
    "maximum_relative_error",
    "build_delivery",
    "build_worker_job",
    "process_order",
    "process_batch",
    "verify_centralized",
    "deliver_order",
]


def main(argv: Sequence[str] | None = None) -> int:
    """``python3 -m tensorfrontier.corrections`` runs the full scenario."""
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    outdir = None
    if argv and argv[0] == "--outdir":
        if len(argv) < 2:
            print("usage: python3 -m tensorfrontier.corrections [--outdir DIR]", file=sys.stderr)
            return 64
        outdir = argv[1]
    try:
        from .correction_scenario import run_demo

        outcome = run_demo(verbose=True, write_artifacts=True, outdir=outdir)
    except Exception as exc:  # noqa: BLE001 - CLI must report any failed check
        print(f"CORRECTION WORKFLOW FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        f"CORRECTION WORKFLOW PASS "
        f"({len(outcome.lines)} log lines, artifacts={outcome.artifacts_dir})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
