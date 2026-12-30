"""One experiment per process. Emit progress and failures as JSON lines."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, NoReturn

from gpu_scheduler_lab.orbit.snapshots import validate_snapshot
from gpu_scheduler_lab.orbit.sources import catalog
from gpu_scheduler_lab.orbit.validation import MAX_INPUT_BYTES, MAX_OUTPUT_BYTES, Row, encode


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError("invalid CLI arguments, see --help")


def _unique_object(pairs: list[tuple[str, Any]]) -> Row:
    obj: Row = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON object key")
        obj[key] = value
    return obj


def _read(path: Path) -> object:
    with path.open("rb") as stream:
        data = stream.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("input exceeds the size limit")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)


def _write(path: Path, result: Row) -> None:
    data = encode(result) + b"\n"
    if len(data) > MAX_OUTPUT_BYTES:
        raise ValueError("result exceeds the size limit")
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            output.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _emit(message: Row) -> None:
    print(json.dumps(message, sort_keys=True, allow_nan=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--catalog", action="store_true", help="List packaged scenarios and limits")
    action.add_argument("--validate-snapshot", type=Path, metavar="FILE")
    action.add_argument("--input", type=Path, metavar="REQUEST")
    parser.add_argument("--output", type=Path, metavar="RESULT")
    try:
        args = parser.parse_args(argv)
        if bool(args.input) != bool(args.output):
            raise ValueError("use --input and --output together")
        if args.catalog:
            _emit(catalog())
        elif args.validate_snapshot:
            _emit(validate_snapshot(_read(args.validate_snapshot)))
        else:
            from gpu_scheduler_lab.orbit import run_experiment

            if args.input.resolve() == args.output.resolve():
                raise ValueError("input and output must be distinct")
            result = run_experiment(_read(args.input), progress=_emit)
            _write(args.output, result)
        return 0
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        code, message = "invalid_json", "Expected a bounded, UTF-8 JSON document."
    except (ValueError, OverflowError) as exc:
        code, message = "invalid_input", str(exc)[:240]
    except OSError:
        code, message = "io_error", "Unable to read the input or write the result."
    except Exception as exc:
        code, message = "simulation_error", f"Experiment failed ({type(exc).__name__})."
    _emit({"error": {"code": code, "message": message}})
    return 2 if code.startswith("invalid") else 1


if __name__ == "__main__":
    sys.exit(main())
