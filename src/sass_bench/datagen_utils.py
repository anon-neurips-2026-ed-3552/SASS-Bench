"""Datagen framework and bit-pattern encoding utilities.

Per [[ADR-0003]] and [[ADR-0008]].

## Overview

Each datagen.py should contain only domain-specific logic and delegate all
boilerplate to this module. The minimal datagen.py pattern is::

    from sass_bench.datagen_utils import run_datagen

    def generate_variant(conf, var):
        # ... compute data and expected values ...
        return input_values, {"output": expected_values}

    run_datagen(generate_variant)

`run_datagen` handles: loading problem.toml, looping variants, writing
input.bin and variant.json, CLI argument parsing, and progress printing.

## File conventions

- **input.bin**: binary buffer of the target input array + scalar values from
  [[inputs]], in declaration order. Output buffers and scratch buffers (e.g.,
  `ready`, `partial_sums`) are allocated by the runtime and never written by
  datagen.
- **variant.json**: JSON with `input_data` and `expected_{array_name}` fields,
  all as integer bit patterns per [[ADR-0008]].
"""

from __future__ import annotations

import inspect
import json
import struct
import sys
from pathlib import Path
from typing import Any, Callable

import tomllib

from sass_bench.types import canonical_base_type, element_mask


# ---------------------------------------------------------------------------
# Struct format helpers
# ---------------------------------------------------------------------------

_STRUCT_FMT: dict[str, str] = {
    "float32": "f",
    "float64": "d",
    "int8":    "B",   # write as unsigned bit pattern — struct.pack("<b") rejects values > 127
    "uint8":   "B",
    "int16":   "H",   # write as unsigned bit pattern
    "uint16":  "H",
    "int32":   "I",   # write as unsigned bit pattern — avoids struct.error for values > 2^31-1
    "uint32":  "I",
    "int64":   "Q",   # write as unsigned bit pattern
    "uint64":  "Q",
    "float16": "e",
    "bf16":    "H",   # stored as raw 16-bit pattern
    "bfloat16": "H",
}


def _struct_fmt(base_type: str) -> str:
    """Return the struct format character for a canonical base type."""
    return _STRUCT_FMT.get(base_type, "I")


# ---------------------------------------------------------------------------
# Low-level IEEE 754 encoders (still exported for domain helpers like to_bf16)
# ---------------------------------------------------------------------------

def f32_bits(x: float) -> int:
    """Return the uint32 bit pattern of a float32 value."""
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f64_bits(x: float) -> int:
    """Return the uint64 bit pattern of a float64 value."""
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def i32_bits(x: int) -> int:
    """Return the uint32 two's-complement bit pattern of a 32-bit integer."""
    return x & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Type-aware JSON encoder (for variant.json)
# ---------------------------------------------------------------------------

def encode_value(v: Any, type_str: str) -> int:
    """Encode a Python value to an integer bit pattern for variant.json.

    float32/float64 → re-encode through struct.pack for correct IEEE 754 bits.
    All other types → mask to element width (assumes v is already a bit pattern
    or an integer).
    """
    base = canonical_base_type(type_str)
    if base == "float32":
        return f32_bits(float(v))
    elif base == "float64":
        return f64_bits(float(v))
    else:
        return int(v) & element_mask(base)


def encode_values(values: list[Any], type_str: str) -> list[int]:
    """Encode a list of values to integer bit patterns."""
    return [encode_value(v, type_str) for v in values]


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def input_element_type(conf: dict, arg_name: str) -> str:
    """Return the canonical element type for a named [[inputs]] entry."""
    for inp in conf.get("inputs", []):
        if inp["name"] == arg_name:
            return canonical_base_type(inp["type"])
    raise ValueError(
        f"Input argument '{arg_name}' not found in problem config. "
        f"Available: {[i['name'] for i in conf.get('inputs', [])]}"
    )


def output_element_type(conf: dict, arr_name: str) -> str:
    """Return the canonical element type for a named expected_outputs array."""
    arrays = conf.get("expected_outputs", {}).get("arrays", {})
    if arr_name not in arrays:
        raise ValueError(
            f"Output array '{arr_name}' not found in problem config. "
            f"Available: {list(arrays.keys())}"
        )
    return canonical_base_type(arrays[arr_name]["type"])


# ---------------------------------------------------------------------------
# File writers
# ---------------------------------------------------------------------------

def write_input_bin(path: Path | str, conf: dict, target_values: list[Any]) -> None:
    """Write input.bin from problem.toml layout.

    Writes:
    1. The declared target array (conf["datagen"]["target"]) as a flat binary
       sequence of elements at the declared element type.
    2. All scalar [[inputs]] entries that have a declared `value`, in their
       declaration order.

    Output buffers and scratch buffers (pointer-type [[inputs]] that are not
    the target and have no declared value) are NOT written — the runtime
    allocates them.
    """
    target_name = conf["datagen"]["target"]
    target_type = input_element_type(conf, target_name)
    target_fmt = "<" + _struct_fmt(target_type)

    # For non-float integer types, mask to the unsigned bit width before packing.
    # This handles signed Python integers (e.g., -1 → 0xFFFFFFFF for int32)
    # and large unsigned values that would overflow signed format.
    _FLOAT_FMTS = {"f", "d", "e"}
    _BITS_FOR_FMT = {"B": 8, "H": 16, "I": 32, "Q": 64}

    def _pack(fmt_char: str, v: Any) -> bytes:
        if fmt_char in _FLOAT_FMTS:
            return struct.pack(f"<{fmt_char}", float(v))
        bits = _BITS_FOR_FMT.get(fmt_char, 32)
        return struct.pack(f"<{fmt_char}", int(v) & ((1 << bits) - 1))

    with open(path, "wb") as f:
        for v in target_values:
            f.write(_pack(target_fmt[-1], v))
        for inp in conf["inputs"]:
            is_pointer = inp["type"].rstrip().endswith("*")
            if not is_pointer and "value" in inp:
                scalar_base = canonical_base_type(inp["type"])
                scalar_fmt_char = _struct_fmt(scalar_base)
                f.write(_pack(scalar_fmt_char, inp["value"]))


def write_variant_json(
    path: Path | str,
    conf: dict,
    variant_name: str,
    input_values: list[Any],
    expected: dict[str, list[Any]],
    **extra_meta: Any,
) -> None:
    """Write variant.json with correctly encoded bit patterns.

    Encoding is derived from problem.toml:
    - input_values encoded using conf["datagen"]["target"] element type
    - expected values encoded using [expected_outputs.arrays.NAME].type

    The output field for array NAME is written as "expected_{NAME}".
    """
    target_name = conf["datagen"]["target"]
    inp_type = input_element_type(conf, target_name)

    record: dict[str, Any] = {
        "variant": variant_name,
        "input_data": encode_values(input_values, inp_type),
        **extra_meta,
    }

    for arr_name, raw_vals in expected.items():
        arr_type = output_element_type(conf, arr_name)
        encoded = encode_values(raw_vals, arr_type)
        # expected_{arr_name}: provisional fallback, overridden by GPU capture in convert
        # expected_{arr_name}_ref: Python reference, retained permanently per [[RFC-0001:C-OUTPUT-CAPTURE]]
        record[f"expected_{arr_name}"] = encoded
        record[f"expected_{arr_name}_ref"] = encoded

    with open(path, "w") as f:
        json.dump(record, f, indent=2)


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------

def run_datagen(
    generate_fn: Callable[[dict, dict], tuple[list[Any], dict[str, list[Any]]]],
) -> None:
    """Run the full datagen pipeline for a problem.

    Discovers problem.toml from the calling datagen.py's directory, loops over
    variants, calls generate_fn for each, writes input.bin and variant.json.

    Only runs when the calling module is executed as __main__.

    Args:
        generate_fn: callable with signature ``(conf, var) -> (input_values, expected)``
            - conf: full loaded problem.toml dict
            - var: variant dict (name, min, max, and any other variant fields)
            - input_values: flat list of Python values for the target input array
            - expected: dict mapping output array name to list of Python values

    Example::

        from sass_bench.datagen_utils import run_datagen

        def generate_variant(conf, var):
            n = conf["datagen"]["n"]
            data = [...]
            expected = compute(data)
            return data, {"output": expected}

        run_datagen(generate_variant)
    """
    # Only run when executed as a script
    caller_frame = inspect.stack()[1]
    caller_file = caller_frame.filename
    caller_module = caller_frame.frame.f_globals.get("__name__")
    if caller_module != "__main__":
        return

    _execute(generate_fn, Path(caller_file).parent)


def _execute(
    generate_fn: Callable[[dict, dict], tuple[list[Any], dict[str, list[Any]]]],
    problem_dir: Path,
) -> None:
    """Internal: run datagen for all (or one filtered) variant."""
    with open(problem_dir / "problem.toml", "rb") as f:
        conf = tomllib.load(f)

    # CLI: --variant NAME
    variant_filter: str | None = None
    if "--variant" in sys.argv:
        idx = sys.argv.index("--variant")
        variant_filter = sys.argv[idx + 1]

    for var in conf.get("variants", []):
        vname = var["name"]
        if variant_filter is not None and vname != variant_filter:
            continue

        input_values, expected = generate_fn(conf, var)

        var_dir = problem_dir / vname
        var_dir.mkdir(exist_ok=True)

        write_input_bin(var_dir / "input.bin", conf, input_values)
        write_variant_json(
            var_dir / "variant.json", conf, vname,
            input_values, expected,
            **_standard_meta(conf, var),
        )

        print(f"  {vname}: n={len(input_values)}", file=sys.stderr)


def _standard_meta(conf: dict, var: dict) -> dict[str, Any]:
    """Extract standard metadata fields to embed in variant.json."""
    meta: dict[str, Any] = {}
    seed = conf.get("datagen", {}).get("seed")
    if seed is not None:
        meta["seed"] = seed
    for k, v in var.items():
        if k != "name":
            meta[k] = v
    return meta
