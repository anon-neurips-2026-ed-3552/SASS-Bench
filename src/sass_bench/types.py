"""Type normalization and storage-width rules for benchmark items."""

from __future__ import annotations


def canonical_base_type(type_str: str) -> str:
    """Normalize semantic type aliases to a canonical scalar type name."""
    base = type_str.rstrip("*").strip().lower()
    aliases = {
        "float": "float32",
        "double": "float64",
        "half": "float16",
    }
    return aliases.get(base, base)


def element_bits(type_str: str) -> int:
    """Return the storage width in bits for one logical element."""
    base = canonical_base_type(type_str)

    fixed = {
        "float64": 64,
        "int64": 64,
        "uint64": 64,
        "float32": 32,
        "int32": 32,
        "uint32": 32,
        "float16": 16,
        "bf16": 16,
        "bfloat16": 16,
        "int16": 16,
        "uint16": 16,
        "fp8": 8,
        "int8": 8,
        "uint8": 8,
        "int4": 4,
        "uint4": 4,
        "nvfp4": 4,
    }
    if base in fixed:
        return fixed[base]

    if base.startswith("fp8"):
        return 8
    if base.startswith("nvfp4"):
        return 4

    return 32


def element_mask(type_str: str) -> int:
    bits = element_bits(type_str)
    return (1 << bits) - 1


def json_integer_width(type_str: str) -> int:
    """Return the width of the JSON integer container used in items/responses."""
    bits = element_bits(type_str)
    return 32 if bits <= 32 else 64
