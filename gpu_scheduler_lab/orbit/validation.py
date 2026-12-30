"""Input gates shared by the ORBIT CLI and its Python API."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

type Row = dict[str, Any]
MAX_INPUT_BYTES = 8 * 1024**2
MAX_OUTPUT_BYTES = 64 * 1024**2
MAX_JOBS = 10_000
MAX_EVENTS = 100_000
MAX_BATCH_EVALUATIONS = 2_000_000
MAX_TIME = 10_000_000


def encode(data: object) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(data: object) -> str:
    return hashlib.sha256(encode(data)).hexdigest()


def mapping(value: object, path: str) -> Row:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{path} must be a JSON object")
    return value


def fields(
    row: Row, path: str, required: set[str], optional: frozenset[str] | set[str] = frozenset()
) -> None:
    missing = required - row.keys()
    if missing:
        raise ValueError(f"{path}.{min(missing)} is required")
    if row.keys() - required - optional:
        raise ValueError(f"{path} contains unsupported fields")


def array(value: object, path: str, limit: int, *, nonempty: bool = False) -> list[Any]:
    if not isinstance(value, list) or not int(nonempty) <= len(value) <= limit:
        raise ValueError(f"{path} must contain {int(nonempty)}..{limit} items")
    return value


def text(value: object, path: str, limit: int = 128) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > limit
        or not value.isprintable()
    ):
        raise ValueError(f"{path} must be nonempty printable text of length <= {limit}")
    return value


def integer(value: object, path: str, low: int = 0, high: int = 2**63 - 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{path} must be an integer in [{low}, {high}]")
    return value


def number(value: object, path: str, high: float = MAX_TIME, *, positive: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not 0 <= value <= high
        or (positive and value <= 0)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{path} must be in {'(0' if positive else '[0'}, {high}]")
    return float(value)
