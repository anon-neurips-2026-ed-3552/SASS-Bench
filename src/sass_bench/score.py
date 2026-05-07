"""Scoring logic. Per [[RFC-0002:C-SCORE]] and [[RFC-0001:C-EVAL]]."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from sass_bench.parse import coerce_register_values
from sass_bench.types import canonical_base_type, element_mask


# Weights per [[RFC-0001:C-EVAL]]
_CHECKPOINT_WEIGHT = 0.4
_OUTPUT_WEIGHT = 0.6


def _normalize_checkpoint_value(value: Any) -> Any:
    """Normalize a checkpoint register value to uint32 bit pattern. Per [[ADR-0008]]."""
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        return value
    import math
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None  # treat NaN/Inf as missing — scores 0 for this value
    v = int(value) & 0xFFFFFFFF
    return v


def _coerce_integer_like(value: Any) -> int | None:
    """Coerce JSON scalar output values to Python ints."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        import math

        if math.isnan(value) or math.isinf(value):
            return None
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        try:
            if s.startswith(("0x", "0X")):
                return int(s, 16)
            return int(s)
        except ValueError:
            return None
    return None


def _normalize_output_value(value: Any, type_str: str) -> int | None:
    """Normalize an output element to its canonical raw bit-pattern encoding."""
    v = _coerce_integer_like(value)
    if v is None:
        return None

    base_type = canonical_base_type(type_str)
    bits = element_mask(base_type)
    width = len(bin(bits)) - 2

    if width < 32:
        # Sub-32-bit elements must be canonically zero-extended in the JSON integer.
        if v < 0 or v > bits:
            return None
        return v

    return v & bits


def score_checkpoints(
    agent_checkpoints: list[dict[str, Any]],
    truth_checkpoints: list[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    """Score checkpoint accuracy. Returns (score, errors)."""
    if not truth_checkpoints:
        return 1.0, []

    truth_by_id = {cp["checkpoint_id"]: cp for cp in truth_checkpoints}
    # Agent checkpoints MUST be a list of dicts per [[RFC-0001:C-QUESTIONS]].
    # Non-conforming formats (e.g., dict keyed by id) are recorded as format errors.
    agent_by_id: dict[str, Any] = {}
    if not isinstance(agent_checkpoints, list):
        return 0.0, [{"error": f"checkpoints is {type(agent_checkpoints).__name__}, expected list"}]
    for cp in agent_checkpoints:
        if isinstance(cp, dict) and "checkpoint_id" in cp:
            agent_by_id[cp["checkpoint_id"]] = cp

    correct = 0
    errors: list[dict[str, Any]] = []

    for cp_id, truth_cp in truth_by_id.items():
        agent_cp = agent_by_id.get(cp_id)
        if agent_cp is None:
            errors.append({"checkpoint_id": cp_id, "error": "missing"})
            continue

        truth_expected = truth_cp.get("expected", {})
        agent_expected = agent_cp.get("expected", {})
        if not isinstance(agent_expected, dict):
            agent_expected = {}

        cp_correct = True
        for reg_name, truth_vals in truth_expected.items():
            agent_vals_raw = agent_expected.get(reg_name)
            if agent_vals_raw is None:
                cp_correct = False
                errors.append({
                    "checkpoint_id": cp_id,
                    "reg": reg_name,
                    "error": "missing register",
                })
                break

            agent_vals = coerce_register_values(agent_vals_raw)
            # Length mismatch: truncated agent response must not score as correct
            if len(agent_vals) < len(truth_vals):
                cp_correct = False
                errors.append({
                    "checkpoint_id": cp_id,
                    "reg": reg_name,
                    "error": f"length mismatch: expected {len(truth_vals)} lanes, got {len(agent_vals)}",
                })
                break
            for i, (t, a) in enumerate(zip(truth_vals, agent_vals)):
                # Skip inactive lanes
                if t == "INACTIVE":
                    continue
                # Per [[ADR-0008]]: all checkpoints are uint32 bit patterns
                t_norm = _normalize_checkpoint_value(t)
                a_norm = _normalize_checkpoint_value(a)
                if a_norm is None or t_norm != a_norm:
                    cp_correct = False
                    errors.append({
                        "checkpoint_id": cp_id,
                        "reg": reg_name,
                        "first_divergence_thread": i,
                        "expected": t,
                        "actual": a,
                    })
                    break
            if not cp_correct:
                break

        if cp_correct:
            correct += 1

    return correct / len(truth_by_id), errors


def _ulp_distance(a: int, b: int, width: int) -> int:
    """Compute ULP distance between two raw bit-pattern integers.

    Uses sign-magnitude reinterpretation so that the total order over all IEEE
    754 float values is preserved, including values across the sign boundary.
    +0.0 and -0.0 are 1 ULP apart (they are adjacent in the total order);
    with ulp_tolerance=1 they are accepted as equal. Per [[ADR-0010]].
    """
    sign_bit = 1 << (width - 1)
    mask = (1 << width) - 1

    def to_total_order(bits: int) -> int:
        bits &= mask
        if bits & sign_bit:          # negative: flip all bits
            return bits ^ mask
        else:                        # non-negative: flip sign bit only
            return bits ^ sign_bit

    return abs(to_total_order(a) - to_total_order(b))


def score_outputs(
    agent_outputs: dict[str, Any],
    truth_outputs: dict[str, Any],
) -> tuple[float, list[dict[str, Any]]]:
    """Score output accuracy using ULP-aware comparison per [[RFC-0001:C-QUESTIONS]].

    When ulp_tolerance == 0 (default), comparison is exact bit-pattern match.
    When ulp_tolerance > 0, ULP distance via sign-magnitude reinterpretation
    is used per [[ADR-0010]].
    """
    if not isinstance(agent_outputs, dict):
        agent_outputs = {}
    truth_arrays = truth_outputs.get("arrays", {})

    if not truth_arrays:
        return 1.0, []

    total_elements = 0
    correct_elements = 0
    errors: list[dict[str, Any]] = []

    for arr_name, truth_arr in truth_arrays.items():
        truth_data = truth_arr.get("data", [])
        arr_type = truth_arr.get("type", "uint32")
        ulp_tol: int = truth_arr.get("ulp_tolerance", 0)

        # Determine bit width for ULP comparison (float types only)
        from sass_bench.types import element_bits as _ebits, canonical_base_type as _cbt
        base = _cbt(arr_type)
        is_float = base in ("float32", "float64", "float16", "bf16", "bfloat16")
        elem_width = _ebits(arr_type)

        agent_arr = agent_outputs.get(arr_name)
        # Agent output MUST be {"data": [...]} per [[RFC-0001:C-QUESTIONS]].
        # Non-conforming formats (e.g., bare list) score 0 for this array.
        if isinstance(agent_arr, dict):
            agent_data = agent_arr.get("data")
        else:
            agent_data = None
        if agent_data is None:
            total_elements += len(truth_data)
            errors.append({"array_name": arr_name, "error": "missing"})
            continue

        first_error_recorded = False
        for i, truth_val in enumerate(truth_data):
            total_elements += 1
            if i >= len(agent_data):
                continue

            t_norm = _normalize_output_value(truth_val, arr_type)
            a_norm = _normalize_output_value(agent_data[i], arr_type)

            if t_norm is None or a_norm is None:
                continue

            if ulp_tol > 0 and is_float:
                dist = _ulp_distance(t_norm, a_norm, elem_width)
                element_correct = dist <= ulp_tol
            else:
                dist = None
                element_correct = (t_norm == a_norm)

            if element_correct:
                correct_elements += 1
            elif not first_error_recorded:
                err: dict[str, Any] = {
                    "array_name": arr_name,
                    "first_divergence_idx": i,
                    "expected": truth_val,
                    "actual": agent_data[i],
                    "value_type": arr_type,
                }
                if dist is not None:
                    err["ulp_distance"] = dist
                errors.append(err)
                first_error_recorded = True

    return correct_elements / total_elements if total_elements > 0 else 1.0, errors


def compute_item_score(checkpoint_score: float, output_score: float) -> float:
    """Compute weighted item score per [[RFC-0001:C-EVAL]]."""
    return _CHECKPOINT_WEIGHT * checkpoint_score + _OUTPUT_WEIGHT * output_score


def _build_ground_truth_index(truth_path: Path) -> dict[str, Path]:
    """Index all full.json files by their 'id' field. Per [[ADR-0002]], [[ADR-0003]]."""
    index: dict[str, Path] = {}
    for f in truth_path.glob("**/full.json"):
        with open(f) as fh:
            item = json.load(fh)
        item_id = item.get("id", "")
        if item_id:
            index[item_id] = f
    return index


def score_offline(raw_dir: str, ground_truth_dir: str, output_path: str) -> None:
    """Offline scoring: re-score raw responses against ground truth."""
    raw_path = Path(raw_dir)
    truth_path = Path(ground_truth_dir)
    gt_index = _build_ground_truth_index(truth_path)
    items: list[dict[str, Any]] = []

    for raw_file in sorted(raw_path.glob("*.json")):
        item_id = raw_file.stem
        truth_file = gt_index.get(item_id)
        if truth_file is None:
            print(f"warning: no ground truth for {item_id}, skipping", file=sys.stderr)
            continue

        with open(raw_file) as f:
            raw = json.load(f)
        with open(truth_file) as f:
            truth = json.load(f)

        agent_response = raw.get("response", {})
        cp_score, cp_errors = score_checkpoints(
            agent_response.get("checkpoints", []),
            truth.get("checkpoints", []),
        )
        out_score, out_errors = score_outputs(
            agent_response.get("outputs", {}),
            truth.get("expected_outputs", {}),
        )
        item_score = compute_item_score(cp_score, out_score)

        items.append({
            "item_id": item_id,
            "checkpoint_score": cp_score,
            "output_score": out_score,
            "item_score": item_score,
            "errors": cp_errors + out_errors,
        })

    benchmark_score = sum(i["item_score"] for i in items) / len(items) if items else 0.0

    report = {
        "items": items,
        "benchmark_score": benchmark_score,
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Scored {len(items)} items. Benchmark score: {benchmark_score:.4f}", file=sys.stderr)
