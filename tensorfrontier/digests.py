"""Bind requests, versions and coordinates into tamper-evident witness tokens."""

import hashlib
import json


def canonical(value):
    if isinstance(value, dict):
        return {key: canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [canonical(item) for item in value]
    return value


def digest(payload):
    body = json.dumps(canonical(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def witness_token(request_id, version, coordinate, assignment):
    return digest(
        {
            "scope": "tensorfrontier.boolean-witness",
            "request": request_id,
            "version": version,
            "coordinate": tuple(coordinate),
            "assignment": tuple(assignment),
        }
    )
