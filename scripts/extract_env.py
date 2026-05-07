"""Emit shell env vars for NVBit extraction from structured [[extract.probes]].

Usage: python scripts/extract_env.py problems/SASS-BENCH-NNN/problem.toml
Output: shell eval-able lines (PROBE_SPEC=..., TARGET_CTA_X=..., etc.)
"""

import sys
import tomllib


def main() -> None:
    toml_path = sys.argv[1]
    with open(toml_path, "rb") as f:
        conf = tomllib.load(f)

    ext = conf.get("extract", {})

    # Build PROBE_SPEC from structured probes (deduplicated point:instr:reg)
    probes = ext.get("probes", [])
    seen: set[tuple[str, int, str]] = set()
    specs: list[str] = []
    for p in probes:
        key = (p.get("point", "after"), p["instr"], p["reg"])
        if key not in seen:
            seen.add(key)
            specs.append(f"{key[0]}:{key[1]}:{key[2]}")

    print(f'PROBE_SPEC="{",".join(specs)}"')
    # Multi-CTA: always capture all CTAs; filtering is done at convert time
    print("TARGET_CTA_X=-1")
    print("TARGET_CTA_Y=-1")
    print("TARGET_CTA_Z=-1")
    print(f"TARGET_WARP={ext.get('target_warp', -1)}")

    # NVBit fallback: emit DUMP_OUTPUTS for kernels not yet updated to write
    # CAPTURE_OUTPUT_FILE directly. Once all kernel.cu files use capture_output(),
    # this path can be removed.
    outputs = ext.get("outputs", [])
    dump_parts = []
    for o in outputs:
        bits = o.get("bits") or o.get("elem_bytes", 4) * 8
        dump_parts.append(f"{o['name']}:{o['arg_idx']}:{o['n']}:{bits}")
    print(f'DUMP_OUTPUTS="{",".join(dump_parts)}"')


if __name__ == "__main__":
    main()
