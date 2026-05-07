#!/usr/bin/env python3
"""Extract key analysis from an agent-sdk run result directory."""

import json
import sys
import os
import glob
import argparse


def extract_tool_code(conversation):
    """Extract Python code the agent wrote from tool_use or tool_calls blocks."""
    codes = []
    for turn in conversation:
        # Agent SDK format: tool_calls field with function.arguments
        for tc in turn.get("tool_calls", []):
            fn = tc.get("function", {})
            name = fn.get("name", "")
            args_str = fn.get("arguments", "")
            try:
                args = json.loads(args_str) if isinstance(args_str, str) else args_str
            except Exception:
                args = {}
            code = args.get("code", args.get("script", args.get("source", "")))
            if code and "execute_python" in name:
                codes.append({"tool": name, "code": code})
        # Old API format: content list with tool_use blocks
        content = turn.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    inp = block.get("input", {})
                    code = inp.get("code", inp.get("script", inp.get("source", "")))
                    if code:
                        codes.append({"tool": block.get("name", ""), "code": code})
    return codes


def extract_tool_results(conversation):
    """Extract Python execution results from tool_result blocks."""
    results = []
    for turn in conversation:
        content = turn.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    c = block.get("content", "")
                    if isinstance(c, list):
                        for cb in c:
                            if isinstance(cb, dict) and cb.get("type") == "text":
                                results.append(cb.get("text", ""))
                    elif isinstance(c, str):
                        results.append(c)
    return results


def get_assistant_reasoning(conversation):
    """Extract assistant text blocks (reasoning, not final JSON)."""
    texts = []
    for i, turn in enumerate(conversation):
        if turn.get("role") != "assistant":
            continue
        content = turn.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    t = block.get("text", "").strip()
                    if t and not (t.startswith("{") and "checkpoints" in t):
                        texts.append(t)
        elif isinstance(content, str):
            t = content.strip()
            if t and not (t.startswith("{") and "checkpoints" in t):
                texts.append(t)
    return texts


def count_tool_calls(conversation):
    """Count how many tool_use blocks are in the conversation."""
    count = 0
    for turn in conversation:
        content = turn.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    count += 1
    return count


def analyze_raw_file(raw_path):
    """Analyze a single raw result file."""
    with open(raw_path) as f:
        d = json.load(f)

    item_id = d.get("item_id", os.path.basename(raw_path).replace(".json", ""))
    conv = d.get("conversation", [])
    total_tokens = d.get("total_tokens", 0)
    latency = d.get("latency_seconds", 0)

    codes = extract_tool_code(conv)
    results = extract_tool_results(conv)
    reasoning = get_assistant_reasoning(conv)
    n_tools = count_tool_calls(conv)

    return {
        "item_id": item_id,
        "total_tokens": total_tokens,
        "latency_seconds": latency,
        "num_tool_calls": n_tools,
        "num_turns": len([t for t in conv if t.get("role") == "assistant"]),
        "codes": codes,
        "tool_results": results,
        "reasoning": reasoning,
    }


def analyze_report_dir(report_dir):
    """Find the most recent report.json and raw/*.json files in a directory."""
    # Find report.json
    report_path = os.path.join(report_dir, "report.json")
    if not os.path.exists(report_path):
        return None

    with open(report_path) as f:
        report = json.load(f)

    raw_dir = os.path.join(report_dir, "raw")
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))

    items_analysis = {}
    for raw_path in raw_files:
        analysis = analyze_raw_file(raw_path)
        items_analysis[analysis["item_id"]] = analysis

    return {
        "report": report,
        "items_analysis": items_analysis,
    }


def find_latest_run(output_dir, problem_substr):
    """Find the most recent run directory for a given problem substring."""
    # Look for directories with report.json that contain the problem
    run_dirs = sorted(glob.glob(os.path.join(output_dir, "*/report.json")))
    matches = []
    for rpath in run_dirs:
        raw_files = glob.glob(os.path.join(os.path.dirname(rpath), "raw", f"*{problem_substr}*.json"))
        if raw_files:
            matches.append(os.path.dirname(rpath))
    if not matches:
        return None
    # Return most recently modified
    return sorted(matches, key=lambda d: os.path.getmtime(os.path.join(d, "report.json")))[-1]


def summarize_errors(items):
    """Summarize error patterns across items."""
    error_types = {}
    for item in items:
        errors = item.get("errors", [])
        for e in errors:
            if "array_name" in e:
                key = f"output:{e['array_name']}"
            elif "reg" in e:
                key = f"checkpoint:{e.get('checkpoint_id','?')}"
            else:
                key = "unknown"
            error_types[key] = error_types.get(key, 0) + 1
    return error_types


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="Path to a run directory (containing report.json)")
    args = parser.parse_args()

    result = analyze_report_dir(args.run_dir)
    if not result:
        print(f"No report.json found in {args.run_dir}", file=sys.stderr)
        sys.exit(1)

    report = result["report"]
    items_analysis = result["items_analysis"]

    print(f"=== {report.get('agent',{}).get('name','?')} | {report.get('condition','?')} ===")
    print(f"Timestamp: {report.get('timestamp','?')}")
    print(f"Benchmark score: {report.get('benchmark_score', '?')}")
    print()

    for item in report.get("items", []):
        iid = item["item_id"]
        print(f"--- {iid} ---")
        print(f"  Score: CP={item.get('checkpoint_score','?'):.4f}  Out={item.get('output_score','?'):.4f}  Item={item.get('item_score','?'):.4f}")
        print(f"  Turns: {item.get('num_turns','?')}  Tool calls: {item.get('num_tool_calls','?')}")

        ia = items_analysis.get(iid, {})
        if ia:
            print(f"  Total tokens: {ia['total_tokens']}  Latency: {ia['latency_seconds']:.1f}s")
            codes = ia.get("codes", [])
            if codes:
                print(f"  Code snippets written: {len(codes)}")
                for j, c in enumerate(codes):
                    code_str = c["code"] if isinstance(c, dict) else c
                    print(f"    Code[{j}] ({len(code_str)} chars): {code_str[:200].replace(chr(10), ' | ')}")

        errors = item.get("errors", [])
        if errors:
            print(f"  Errors ({len(errors)}):")
            for e in errors[:3]:
                if "array_name" in e:
                    print(f"    output[{e['array_name']}] idx={e.get('first_divergence_idx','?')}: expected={e.get('expected','?')} actual={e.get('actual','?')}")
                elif "checkpoint_id" in e:
                    print(f"    {e['checkpoint_id']} reg={e.get('reg','?')} thread={e.get('first_divergence_thread','?')}: expected={e.get('expected','?')} actual={e.get('actual','?')}")
            if len(errors) > 3:
                print(f"    ... and {len(errors)-3} more errors")
        print()
