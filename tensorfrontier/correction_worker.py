"""Independent acceptance worker for additive correction deliveries.

This module has two faces:

* :func:`accept_job` runs *inside* a fresh worker process.  It applies the
  accepted additive receipts to the complete source batch it is given and
  recomputes the centralized result with the one-shot independent oracle
  :func:`tensorfrontier.reference.evaluate` (not the binary-plan execution
  path used by the receiver pipeline).  It also meters the worker's own peak
  resident set size.
* :func:`run_acceptance_worker` is the parent-side launcher that spawns the
  isolated worker process and reads its JSON verdict.

The delivered correction archive never contains the full sources; the acceptance
job is a local work item assembled by the receiver from its retained complete
source batch.
"""

from __future__ import annotations

import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

WORKER_SCRIPT = Path(__file__).resolve()
PACKAGE_ROOT = WORKER_SCRIPT.parent.parent


class WorkerAcceptanceError(RuntimeError):
    """The independent worker failed to produce a verdict."""


def resident_peak_bytes() -> tuple[int, dict[str, int | None]]:
    """Peak resident set size in bytes with two independent Linux watermarks."""
    rusage_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    vmhwm_kb: int | None = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                vmhwm_kb = int(line.split()[1])
                break
    except OSError:
        vmhwm_kb = None
    watermark_kb = max(rusage_kb, vmhwm_kb or 0)
    return watermark_kb * 1024, {"ru_maxrss_kb": rusage_kb, "vmhwm_kb": vmhwm_kb}


def _aggregate(receipts: Sequence[Mapping[str, Any]]) -> dict[tuple[str, tuple[int, ...]], float]:
    buckets: dict[tuple[str, tuple[int, ...]], list[float]] = {}
    for receipt in receipts:
        key = (str(receipt["input_id"]), tuple(int(c) for c in receipt["coordinate"]))
        buckets.setdefault(key, []).append(float(receipt["delta"]))
    return {key: math.fsum(values) for key, values in buckets.items()}


def _change_record(
    coordinate: tuple[int, ...], old_value: float, new_value: float, ndigits: int
) -> dict[str, Any]:
    change = new_value - old_value
    rounded_old = round(old_value, ndigits)
    rounded_new = round(new_value, ndigits)
    return {
        "coordinate": list(coordinate),
        "old_value": old_value,
        "new_value": new_value,
        "change": change,
        "rounded_old": float(rounded_old),
        "rounded_new": float(rounded_new),
        "rounded_equal": rounded_old == rounded_new,
        "change_preserved": rounded_old == rounded_new and change != 0.0,
    }


def accept_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the corrected centralized result and meter this process."""
    # Imported lazily so the parent-side launcher module stays import-light and
    # the worker's numeric path is the independent reference oracle.
    from tensorfrontier.network import compile
    from tensorfrontier.reference import evaluate as reference_evaluate
    from tensorfrontier.tensor import Tensor

    geometry_data = job["geometry"]
    output = tuple(geometry_data["output"])
    input_specs = tuple(
        (str(item["input_id"]), tuple(item["axes"]), tuple(int(d) for d in item["shape"]))
        for item in geometry_data["inputs"]
    )

    sources: list[Tensor] = []
    source_by_id: dict[str, Tensor] = {}
    for item in job["sources"]:
        tensor = Tensor(
            tuple(item["axes"]),
            tuple(int(d) for d in item["shape"]),
            tuple(float(v) for v in item["values"]),
        )
        sources.append(tensor)
        source_by_id[str(item["input_id"])] = tensor

    effective = _aggregate(job.get("receipts", ()))

    corrected: list[Tensor] = []
    for input_id, axes, shape in input_specs:
        base = source_by_id[input_id]
        values = list(base.values)
        strides = []
        length = 1
        for size in reversed(shape):
            strides.append(length)
            length *= size
        strides = tuple(reversed(strides))
        for (target_id, coordinate), delta in effective.items():
            if target_id != input_id:
                continue
            flat = sum(c * stride for c, stride in zip(coordinate, strides))
            values[flat] = base.values[flat] + delta
        corrected.append(Tensor(axes, shape, tuple(values)))

    network = compile(tuple(corrected), output)
    oracle = reference_evaluate(network)
    new_values = tuple(float(v) for v in oracle.values)
    old_values = tuple(float(v) for v in job["old_values"])
    ndigits = int(job.get("publish_ndigits", 6))

    sizes: dict[str, int] = {}
    for _id, axes, shape in input_specs:
        for axis, extent in zip(axes, shape):
            sizes.setdefault(axis, extent)
    from itertools import product

    coordinates = tuple(product(*(range(sizes[axis]) for axis in output)))
    records = [
        _change_record(coord, old, new, ndigits)
        for coord, old, new in zip(coordinates, old_values, new_values)
    ]
    peak_bytes, watermarks = resident_peak_bytes()
    return {
        "ok": True,
        "worker_pid": os.getpid(),
        "worker_script": str(WORKER_SCRIPT),
        "new_values": list(new_values),
        "changes": [record["change"] for record in records],
        "change_records": records,
        "output_axes": list(output),
        "peak_rss_bytes": peak_bytes,
        "rss_watermarks": watermarks,
        "effective": [
            {
                "input_id": key[0],
                "coordinate": list(key[1]),
                "delta": value,
            }
            for key, value in sorted(effective.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        ],
    }


def _worker_main(job_path: Path, result_path: Path) -> int:
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
        verdict = accept_job(job)
        result_path.write_text(
            json.dumps(verdict, sort_keys=True, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        return 0
    except BaseException as exc:  # report any acceptance failure as a verdict
        result_path.write_text(
            json.dumps(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "peak_rss_bytes": resident_peak_bytes()[0],
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        return 2


@contextmanager
def _job_directory(workdir: str | Path | None):
    if workdir is None:
        with tempfile.TemporaryDirectory(prefix="tf-correction-accept-") as directory:
            yield Path(directory)
    else:
        directory = Path(workdir)
        directory.mkdir(parents=True, exist_ok=True)
        yield directory


def run_acceptance_worker(
    job: Mapping[str, Any],
    *,
    workdir: str | Path | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Spawn the isolated acceptance worker and return its verdict dictionary."""
    with _job_directory(workdir) as directory:
        token = uuid.uuid4().hex
        job_path = directory / f"accept-job-{token}.json"
        result_path = directory / f"accept-result-{token}.json"
        job_path.write_text(
            json.dumps(job, sort_keys=True, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        command = [
            sys.executable,
            "-I",
            str(WORKER_SCRIPT),
            str(job_path),
            str(result_path),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise WorkerAcceptanceError(
                f"acceptance worker timed out after {timeout:.0f}s"
            ) from exc

        if not result_path.exists():
            raise WorkerAcceptanceError(
                "acceptance worker produced no result file "
                f"(exit={completed.returncode}, stdout={completed.stdout[-500:]!r}, "
                f"stderr={completed.stderr[-1000:]!r})"
            )
        try:
            verdict = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise WorkerAcceptanceError(
                f"acceptance worker result is not JSON: {exc}; "
                f"stderr={completed.stderr[-1000:]!r}"
            ) from exc

    if not verdict.get("ok"):
        raise WorkerAcceptanceError(
            f"acceptance worker failed: {verdict.get('error')}\n"
            f"{verdict.get('traceback', '')[-2000:]}"
        )
    return verdict


def main(argv: Sequence[str]) -> int:
    if len(argv) != 3:
        print("usage: python -m tensorfrontier.correction_worker JOB.json RESULT.json", file=sys.stderr)
        return 64
    # When launched as a script under -I the workspace root is not on sys.path;
    # make the package importable before loading tensorfrontier.
    if str(PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT))
    return _worker_main(Path(argv[1]), Path(argv[2]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
