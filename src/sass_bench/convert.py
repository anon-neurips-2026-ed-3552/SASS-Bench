"""Conversion utilities for benchmark items. Per [[RFC-0001:C-ITEM-FORMAT]], [[ADR-0002]]."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from sass_bench.prompt import strip_ground_truth
from sass_bench.types import canonical_base_type, element_mask


# A checkpoint gate: specifies which (instruction, register) to checkpoint.
# Example: {"instr_idx": 14, "reg": "R3", "point": "after"}
CheckpointGate = dict[str, Any]


def from_problem_dir(problem_dir: str | Path) -> list[dict[str, Any]]:
    """Generate full-variant benchmark items from a problem directory.

    Per [[ADR-0002]], [[ADR-0003]]: reads problem.toml, discovers variants,
    and generates one benchmark item per variant using variant/raw.jsonl +
    variant/variant.json for input data and expected outputs.

    Returns a list of (variant_name, item) tuples.
    """
    problem_dir = Path(problem_dir)
    toml_path = problem_dir / "problem.toml"

    if not toml_path.exists():
        print(f"error: problem.toml not found in {problem_dir}", file=sys.stderr)
        sys.exit(1)

    with open(toml_path, "rb") as f:
        conf = tomllib.load(f)

    base_id = conf["problem"]["id"]
    probes = conf.get("extract", {}).get("probes", [])
    gates = _parse_probes(probes)

    launch = conf["launch"]
    launch_config = {
        "grid": list(launch["grid"]),
        "block": list(launch["block"]),
        "shared_mem_bytes": launch.get("shared_mem_bytes", 0),
    }

    variants = conf.get("variants", [])
    if not variants:
        # Legacy: no variants, use raw.jsonl at problem root
        jsonl_path = problem_dir / "raw.jsonl"
        if not jsonl_path.exists():
            print(f"error: no variants and no raw.jsonl in {problem_dir}", file=sys.stderr)
            sys.exit(1)
        arguments = _build_arguments(conf["inputs"])
        arrays = _build_arrays(conf.get("expected_outputs", {}).get("arrays", {}))
        item = from_extractor(
            jsonl_path=jsonl_path, item_id=base_id,
            launch_config=launch_config, inputs={"arguments": arguments},
            expected_outputs={"arrays": arrays},
            gates=gates if gates else None, metadata=conf.get("metadata"),
        )
        return [("default", item)]

    results = []
    for var in variants:
        vname = var["name"]
        var_dir = problem_dir / vname
        jsonl_path = var_dir / "raw.jsonl"
        vmeta_path = var_dir / "variant.json"

        if not jsonl_path.exists():
            print(f"warning: {var_dir}/raw.jsonl not found, skipping", file=sys.stderr)
            continue

        # Load variant-specific input data and expected output
        if vmeta_path.exists():
            with open(vmeta_path) as f:
                vmeta = json.load(f)
        else:
            print(f"warning: {vmeta_path} not found, skipping", file=sys.stderr)
            continue

        # Build arguments with variant data
        arguments = _build_arguments_with_variant(conf["inputs"], conf["datagen"]["target"], vmeta)

        # Build expected outputs: prefer outputs.bin (kernel binary ground truth),
        # fall back to variant.json Python reference. Per [[RFC-0001:C-OUTPUT-CAPTURE]].
        arrays_conf = conf.get("expected_outputs", {}).get("arrays", {})
        outputs_bin = var_dir / "outputs.bin"
        if outputs_bin.exists():
            arrays = _build_arrays_from_outputs_bin(arrays_conf, outputs_bin, vmeta)
        else:
            arrays = _build_arrays_with_variant(arrays_conf, vmeta)

        item_id = f"{base_id}-{vname}"
        item = from_extractor(
            jsonl_path=jsonl_path, item_id=item_id,
            launch_config=launch_config, inputs={"arguments": arguments},
            expected_outputs={"arrays": arrays},
            gates=gates if gates else None, metadata=conf.get("metadata"),
        )

        # Embed datagen_agent.py if opted in via [datagen] agent_script = true.
        # The template is rendered with variant-specific parameters.
        if conf.get("datagen", {}).get("agent_script", False):
            script_path = problem_dir / "datagen_agent.py"
            if script_path.exists():
                template = script_path.read_text()
                datagen = conf.get("datagen", {})
                template_vars = {
                    "SEED": datagen.get("seed", 42),
                    "N": datagen.get("n", 256),
                    "MIN_VAL": var.get("min", 0),
                    "MAX_VAL": var.get("max", 0),
                    **{k.upper(): v for k, v in var.items() if k != "name"},
                }
                item["datagen_script"] = template.format(**template_vars)
            else:
                print(
                    f"warning: agent_script=true but {script_path} not found",
                    file=sys.stderr,
                )

        results.append((vname, item))

    return results


def _value_to_bits(value: Any, type_str: str) -> Any:
    """Convert a value to its raw integer bit pattern.

    Per [[ADR-0008]] and [[RFC-0001:C-QUESTIONS]], values in variant.json
    are ALWAYS pre-encoded integer bit patterns.  This function simply
    passes through the integer with width masking -- no float re-encoding.
    """
    base_type = canonical_base_type(type_str.rstrip("*"))
    return int(value) & element_mask(base_type)


def _data_to_bits(data: list[Any], type_str: str) -> list[Any]:
    """Convert a list of semantic values to raw integer bit patterns."""
    return [_value_to_bits(v, type_str) for v in data]


def _build_arguments(inputs_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    arguments = []
    for inp in inputs_list:
        arg: dict[str, Any] = {"name": inp["name"], "type": inp["type"]}
        if "data" in inp:
            arg["data"] = inp["data"]
        if "value" in inp:
            arg["value"] = inp["value"]
        arguments.append(arg)
    return arguments


def _build_arguments_with_variant(
    inputs_list: list[dict[str, Any]], target: str, vmeta: dict[str, Any]
) -> list[dict[str, Any]]:
    """Build arguments with raw bit-pattern conversion."""
    arguments = []
    for inp in inputs_list:
        arg: dict[str, Any] = {"name": inp["name"], "type": inp["type"]}
        if inp["name"] == target:
            arg["data"] = _data_to_bits(vmeta["input_data"], inp["type"])
        elif "data" in inp:
            arg["data"] = _data_to_bits(inp["data"], inp["type"])
        if "value" in inp:
            arg["value"] = _value_to_bits(inp["value"], inp["type"])
        arguments.append(arg)
    return arguments


def _build_arrays(arrays_conf: dict[str, Any]) -> dict[str, Any]:
    arrays: dict[str, Any] = {}
    for arr_name, arr_conf in arrays_conf.items():
        entry: dict[str, Any] = {"type": arr_conf["type"]}
        if "data" in arr_conf:
            entry["data"] = arr_conf["data"]
        # Per [[RFC-0001:C-QUESTIONS]] and [[ADR-0010]]: propagate ulp_tolerance
        if "ulp_tolerance" in arr_conf:
            entry["ulp_tolerance"] = arr_conf["ulp_tolerance"]
        arrays[arr_name] = entry
    return arrays


def _build_arrays_from_outputs_bin(
    arrays_conf: dict[str, Any], outputs_bin: Path, vmeta: dict[str, Any]
) -> dict[str, Any]:
    """Build expected output arrays from kernel binary's outputs.bin.

    outputs.bin contains raw output array bytes concatenated in the order
    arrays appear in [expected_outputs.arrays]. Element count is inferred
    from vmeta's expected_* field lengths (same as Python reference).
    Each element is read as its declared type's raw bit pattern (uint32 for
    ≤32-bit, uint64 for 64-bit), per [[ADR-0008]], [[RFC-0001:C-OUTPUT-CAPTURE]].
    """
    from sass_bench.types import element_bits as _ebits

    raw = outputs_bin.read_bytes()
    arrays: dict[str, Any] = {}
    offset = 0
    arr_names = list(arrays_conf.keys())

    for i, arr_name in enumerate(arr_names):
        arr_conf = arrays_conf[arr_name]
        type_str = arr_conf["type"]
        bits = _ebits(type_str)
        elem_bytes = (bits + 7) // 8

        # Infer n from vmeta (Python reference has the same count)
        ref_key = f"expected_{arr_name}"
        ref = vmeta.get(ref_key) or vmeta.get("expected_output")
        if ref is not None:
            n = len(ref)
        elif i == len(arr_names) - 1:
            n = (len(raw) - offset) // elem_bytes
        else:
            raise ValueError(
                f"Cannot infer element count for output '{arr_name}'; "
                f"ensure variant.json has '{ref_key}'"
            )

        data = []
        for _ in range(n):
            chunk = raw[offset:offset + elem_bytes]
            offset += elem_bytes
            if bits <= 32:
                val = int.from_bytes(chunk.ljust(4, b"\x00"), "little")
                val &= (1 << bits) - 1
                data.append(val)
            else:
                val = int.from_bytes(chunk, "little")
                data.append(val)

        entry: dict[str, Any] = {"type": type_str, "data": data}
        if "ulp_tolerance" in arr_conf:
            entry["ulp_tolerance"] = arr_conf["ulp_tolerance"]
        arrays[arr_name] = entry

    return arrays


def _build_arrays_with_variant(
    arrays_conf: dict[str, Any], vmeta: dict[str, Any]
) -> dict[str, Any]:
    """Build output arrays with raw bit-pattern conversion."""
    arrays: dict[str, Any] = {}
    for arr_name, arr_conf in arrays_conf.items():
        # Look for per-array key first (e.g., "expected_count" for "count"),
        # then fall back to "expected_output".
        data = vmeta.get(f"expected_{arr_name}", vmeta.get("expected_output"))
        entry: dict[str, Any] = {
            "type": arr_conf["type"],
            "data": _data_to_bits(data, arr_conf["type"]),
        }
        if "ulp_tolerance" in arr_conf:
            entry["ulp_tolerance"] = arr_conf["ulp_tolerance"]
        arrays[arr_name] = entry
    return arrays


def _parse_probes(probes: list[dict[str, Any]]) -> list[CheckpointGate]:
    """Parse structured [[extract.probes]] into checkpoint gates.

    Each probe dict has:
        instr (int, required): instruction index
        reg (str, required): register name
        point (str, default "after"): "before" or "after"
        warp (int, default 0): logical warp index
        iteration (int, default 0): loop iteration index
        cta (int, default 0): logical CTA index
        disabled (bool, default False): if True, the probe is dropped from
          the generated item (not surfaced to the model, not scored). The
          raw.jsonl reg_state record remains for audit. Use to retract a
          checkpoint that turned out to capture non-derivable state without
          rerunning extraction.
    """
    gates = []
    for p in probes:
        if p.get("disabled", False):
            continue
        gate: CheckpointGate = {
            "instr_idx": p["instr"],
            "reg": p["reg"],
            "point": p.get("point", "after"),
            "iteration": p.get("iteration", 0),
            "cta": p.get("cta", 0),
        }
        warp = p.get("warp")
        if warp is not None and warp != 0:
            gate["logical_warp"] = warp
        gates.append(gate)
    return gates


def from_extractor(
    jsonl_path: str | Path,
    item_id: str,
    launch_config: dict[str, Any],
    inputs: dict[str, Any],
    expected_outputs: dict[str, Any],
    gates: list[CheckpointGate] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert raw NVBit extractor JSONL output to a benchmark item.

    Per [[RFC-0001:C-GROUND-TRUTH]], the extractor produces JSON-lines:
      - Line 1: {"type":"sass_listing", ...} with full SASS disassembly
      - Remaining: {"type":"reg_state", ...} with per-instruction register records

    Args:
        gates: Explicit checkpoint gates. Each gate is a dict with:
            - instr_idx (int, required): instruction index
            - reg (str, required): register to query (e.g., "R3")
            - point (str, optional): "before" or "after" (default: "after")
          The function looks up matching reg_state records and extracts values.
          If None, no checkpoints are generated.
    """
    jsonl_path = Path(jsonl_path)
    sass_listing: dict[str, Any] | None = None
    reg_states: list[dict[str, Any]] = []
    output_buffers: dict[str, list[int]] = {}  # Per [[RFC-0001:C-OUTPUT-CAPTURE]]

    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record["type"] == "sass_listing":
                sass_listing = record
            elif record["type"] == "reg_state":
                reg_states.append(record)
            elif record["type"] == "output_buffer":
                output_buffers[record["name"]] = record["data"]

    if sass_listing is None:
        print(f"error: no sass_listing found in {jsonl_path}", file=sys.stderr)
        sys.exit(1)

    # Build instruction index for SASS descriptions
    instr_by_idx = {i["idx"]: i for i in sass_listing["instructions"]}

    # Build kernel object per [[RFC-0001:C-ITEM-FORMAT]]
    kernel = {
        "name": sass_listing["func"],
        "mangled": sass_listing["mangled"],
        "sass_listing": _convert_instructions(sass_listing["instructions"]),
        "num_registers": sass_listing["num_registers"],
        "sm_arch": metadata.get("sm_arch", "unknown") if metadata else "unknown",
    }

    # Build checkpoints from explicit gates
    grid_dims = launch_config.get("grid", [1, 1, 1]) if launch_config else None
    checkpoints: list[dict[str, Any]] = []
    if gates:
        checkpoints = _resolve_gates(gates, reg_states, instr_by_idx, grid_dims)

    # Per [[RFC-0001:C-OUTPUT-CAPTURE]]: override expected_outputs with GPU-captured
    # data from raw.jsonl ONLY when no value has been loaded already from outputs.bin.
    # The host-emitted outputs.bin reflects the actual h_result variable on the host
    # after kernel completion, while raw.jsonl's output_buffer record reads
    # `kparams[arg_idx]` which can be wrong if arg_idx is misconfigured. When both
    # exist, outputs.bin is the canonical truth.
    if output_buffers:
        for arr_name, gpu_data in output_buffers.items():
            arrs = expected_outputs.get("arrays", {})
            if arr_name in arrs and not arrs[arr_name].get("data"):
                arrs[arr_name]["data"] = gpu_data

    item: dict[str, Any] = {
        "schema_version": 1,
        "id": item_id,
        "kernel": kernel,
        "launch_config": launch_config,
        "inputs": inputs,
        "checkpoints": checkpoints,
        "expected_outputs": expected_outputs,
        "metadata": metadata or {},
    }

    return item


def _resolve_gates(
    gates: list[CheckpointGate],
    reg_states: list[dict[str, Any]],
    instr_by_idx: dict[int, dict[str, Any]],
    grid_dims: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Resolve checkpoint gates against reg_state records.

    Supports logical CTA, logical warp selection, and loop iteration indexing.
    Physical warp IDs are translated to logical warps (0-indexed by sorted
    physical ID) per CTA. CTA coordinates from NVBit records are converted
    to linear logical CTA indices.
    """
    from collections import defaultdict

    gx = grid_dims[0] if grid_dims else 1
    gy = grid_dims[1] if grid_dims and len(grid_dims) > 1 else 1

    def _cta_to_linear(cta: list[int]) -> int:
        return cta[0] + cta[1] * gx + cta[2] * gx * gy

    # Build per-CTA physical-to-logical warp mapping.
    cta_phys_warps: dict[int, set[int]] = defaultdict(set)
    for rs in reg_states:
        lcta = _cta_to_linear(rs["cta"])
        cta_phys_warps[lcta].add(rs["warp"])

    cta_logical_to_phys: dict[int, dict[int, int]] = {}
    for lcta, phys_set in cta_phys_warps.items():
        sorted_phys = sorted(phys_set)
        cta_logical_to_phys[lcta] = {i: p for i, p in enumerate(sorted_phys)}

    # Index: (instr_idx, point, logical_cta, physical_warp) -> [records]
    rs_by_key: dict[tuple[int, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for rs in reg_states:
        lcta = _cta_to_linear(rs["cta"])
        key = (rs["instr_idx"], rs["point"], lcta, rs["warp"])
        rs_by_key[key].append(rs)

    checkpoints = []
    for gate in gates:
        instr_idx = gate["instr_idx"]
        reg_name = gate["reg"]
        point = gate.get("point", "after")
        iteration = gate.get("iteration", 0)
        target_cta = gate.get("cta", 0)
        target_logical = gate.get("logical_warp", 0)

        # Map logical warp to physical within this CTA
        l2p = cta_logical_to_phys.get(target_cta, {})
        target_phys = l2p.get(target_logical)
        if target_phys is None:
            print(
                f"warning: logical warp {target_logical} not found in CTA {target_cta} "
                f"(available: {list(l2p.keys())}), "
                f"skipping gate (instr={instr_idx}, point={point})",
                file=sys.stderr,
            )
            continue

        # Look up records for this (instr_idx, point, logical_cta, physical_warp)
        records = rs_by_key.get((instr_idx, point, target_cta, target_phys), [])

        # Per [[WI-2026-03-31-003]]: match on explicit iteration field
        rs = None
        for candidate in records:
            if candidate.get("iteration", 0) == iteration:
                rs = candidate
                break
        if rs is None:
            available_iters = [r.get("iteration", 0) for r in records]
            print(
                f"warning: iteration {iteration} not found for gate "
                f"(instr={instr_idx}, point={point}, cta={target_cta}, warp={target_logical}), "
                f"available iterations: {available_iters}, skipping",
                file=sys.stderr,
            )
            continue

        # Find the requested register in the record
        reg_values_raw: list[Any] | None = None
        for reg in rs["regs"]:
            if reg["reg"] == reg_name:
                reg_values_raw = reg["values"]
                break

        if reg_values_raw is None:
            print(
                f"warning: register {reg_name} not in {point} record "
                f"for instr {instr_idx}, skipping",
                file=sys.stderr,
            )
            continue

        # Per [[ADR-0008]]: all checkpoint values are uint32
        reg_values = _normalize_reg_values(reg_values_raw)

        instr_info = instr_by_idx.get(instr_idx, {})
        sass_str = instr_info.get("sass", "")

        # Build checkpoint ID: include @W, #N, $C only when non-default
        cp_id = f"{point}-i{instr_idx}-{reg_name}"
        if target_logical != 0:
            cp_id += f"@{target_logical}"
        if iteration > 0:
            cp_id += f"#{iteration}"
        if target_cta != 0:
            cp_id += f"${target_cta}"

        # Build location
        location: dict[str, Any] = {
            "instr_idx": instr_idx,
            "point": point,
            "cta": target_cta,
            "warp": target_logical,
        }
        if iteration > 0:
            location["iteration"] = iteration

        cp = {
            "checkpoint_id": cp_id,
            "description": f"{reg_name} {point} instruction {instr_idx}: {sass_str}",
            "location": location,
            "queries": [{"reg": reg_name}],
            "expected": {reg_name: reg_values},
        }
        checkpoints.append(cp)

    return checkpoints


def _normalize_reg_values(raw_values: list[Any]) -> list[Any]:
    """Normalize raw extractor values to uint32. Per [[ADR-0008]]."""
    result = []
    for v in raw_values:
        if v == "INACTIVE":
            result.append("INACTIVE")
            continue
        result.append(int(v) & 0xFFFFFFFF)
    return result


def _convert_instructions(raw_instrs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert extractor instruction format to benchmark item format."""
    result = []
    for instr in raw_instrs:
        converted: dict[str, Any] = {
            "idx": instr["idx"],
            "offset": instr["offset"],
            "sass": instr["sass"],
            "opcode": instr.get("opcode_short", instr.get("opcode", "")),
        }
        # Convert operands
        ops = []
        for op in instr.get("operands", []):
            cop: dict[str, Any] = {
                "type": op["type"],
                "str": op.get("str", ""),
                "width_bytes": op.get("nbytes", 4),
            }
            # Add type-specific value
            if "reg" in op:
                cop["value"] = op["reg"]
            elif "ureg" in op:
                cop["value"] = op["ureg"]
            elif "pred" in op:
                cop["value"] = op["pred"]
            elif "upred" in op:
                cop["value"] = op["upred"]
            elif "imm" in op:
                cop["value"] = op["imm"]
            elif "cbank_id" in op:
                cop["value"] = f"c[0x{op['cbank_id']:x}][0x{op['cbank_offset']:x}]"
            ops.append(cop)
        converted["operands"] = ops

        # Preserve memory/predicate metadata
        if instr.get("load"):
            converted["load"] = True
        if instr.get("store"):
            converted["store"] = True
        if "mem_space" in instr:
            converted["mem_space"] = instr["mem_space"]
        if "pred" in instr:
            converted["pred"] = instr["pred"]

        result.append(converted)
    return result


def generate_all(problems_dir: str) -> None:
    """Generate full.json and agent.json for all problem directories.

    Per [[ADR-0002]], [[ADR-0003]]: processes each problem with variants.
    Outputs full.json and agent.json per variant in variant subdirectories.
    """
    problems_path = Path(problems_dir)
    if not problems_path.exists():
        print(f"error: directory not found: {problems_path}", file=sys.stderr)
        sys.exit(1)

    count = 0
    for problem_dir in sorted(problems_path.iterdir()):
        if not problem_dir.is_dir():
            continue
        if not (problem_dir / "problem.toml").exists():
            continue

        # Read datagen target for inline data stripping
        with open(problem_dir / "problem.toml", "rb") as tf:
            prob_conf = tomllib.load(tf)
        datagen_target = prob_conf.get("datagen", {}).get("target", "")

        variant_items = from_problem_dir(problem_dir)
        for vname, item in variant_items:
            item_id = item["id"]

            # Write into variant subdir (or problem root for legacy)
            if vname == "default":
                out_dir = problem_dir
            else:
                out_dir = problem_dir / vname
                out_dir.mkdir(exist_ok=True)

            with open(out_dir / "full.json", "w") as f:
                json.dump(item, f, indent=2)

            agent_item = strip_ground_truth(item)

            # Strip inline data when datagen_script is present —
            # agent should run the script to generate data instead.
            if "datagen_script" in agent_item:
                for arg in agent_item.get("inputs", {}).get("arguments", []):
                    if arg["name"] == datagen_target:
                        arg.pop("data", None)

            with open(out_dir / "agent.json", "w") as f:
                json.dump(agent_item, f, indent=2)

            print(f"  {item_id}: {len(item['checkpoints'])} checkpoints", file=sys.stderr)
            count += 1

    print(f"Generated {count} items in {problems_path}", file=sys.stderr)


def prepare_agent_variant(full_variant_dir: str, output_dir: str) -> None:
    """Strip ground truth from full-variant items to produce agent variants.

    Per [[RFC-0001:C-ITEM-FORMAT]], removes checkpoints[].expected and
    expected_outputs.arrays[].data fields.
    """
    src = Path(full_variant_dir)
    dst = Path(output_dir)

    if not src.exists():
        print(f"error: directory not found: {src}", file=sys.stderr)
        sys.exit(1)

    dst.mkdir(parents=True, exist_ok=True)
    count = 0

    for item_file in sorted(src.glob("*.json")):
        with open(item_file) as f:
            item = json.load(f)

        agent_item = strip_ground_truth(item)

        with open(dst / item_file.name, "w") as f:
            json.dump(agent_item, f, indent=2)

        count += 1

    print(f"Prepared {count} agent-variant items in {dst}", file=sys.stderr)
