"""CLI entry point for sass-bench."""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="sass-bench", description="SASS-Bench evaluation pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # sass-bench run
    run_parser = subparsers.add_parser("run", help="Execute a full evaluation run")
    run_parser.add_argument("config", help="Path to run configuration TOML file")
    run_parser.add_argument("--dry-run", action="store_true", help="Validate config and print first prompt without calling API")
    run_parser.add_argument("--problem", help="Regex filter on problem directory name (re.search); plain strings match as substrings (e.g. '002', '0[12]', 'warp|reduce')")
    run_parser.add_argument("--variant", help="Regex filter on variant directory name (re.search); plain strings match as substrings (e.g. 'positive', 'positive|signed')")
    run_parser.add_argument("--retry", action="store_true", help="Re-run only items with no valid score in DB")
    run_parser.add_argument("--workers", type=int, default=None, help="Number of concurrent workers (overrides config run.workers, per [[ADR-0009]])")

    # sass-bench score
    score_parser = subparsers.add_parser("score", help="Offline scoring of raw responses")
    score_parser.add_argument("raw_dir", help="Directory containing raw API responses")
    score_parser.add_argument("ground_truth_dir", help="Directory containing full-variant benchmark items")
    score_parser.add_argument("-o", "--output", required=True, help="Output report path")

    # sass-bench prepare
    prepare_parser = subparsers.add_parser("prepare", help="Strip ground truth to produce agent variant")
    prepare_parser.add_argument("full_variant_dir", help="Directory containing full-variant benchmark items")
    prepare_parser.add_argument("-o", "--output", required=True, help="Output directory for agent variant items")

    # sass-bench generate
    gen_parser = subparsers.add_parser("generate", help="Generate benchmark items from problem directories")
    gen_parser.add_argument("problems_dir", help="Directory containing problem subdirectories")

    # sass-bench report
    report_parser = subparsers.add_parser("report", help="Generate best-of consolidated report from DB")
    report_parser.add_argument("config", help="Path to run configuration TOML file")

    # sass-bench generate-inputs
    geninp_parser = subparsers.add_parser("generate-inputs", help="Run per-problem datagen.py scripts")
    geninp_parser.add_argument("problems_dir", help="Directory containing problem subdirectories")

    args = parser.parse_args()

    if args.command == "run":
        from sass_bench.pipeline import run_evaluation

        run_evaluation(
            args.config,
            dry_run=args.dry_run,
            problem=args.problem,
            variant=args.variant,
            retry=args.retry,
            workers_override=args.workers,
        )
    elif args.command == "score":
        from sass_bench.score import score_offline

        score_offline(args.raw_dir, args.ground_truth_dir, args.output)
    elif args.command == "prepare":
        from sass_bench.convert import prepare_agent_variant

        prepare_agent_variant(args.full_variant_dir, args.output)
    elif args.command == "report":
        from sass_bench.pipeline import generate_report

        generate_report(args.config)
    elif args.command == "generate":
        from sass_bench.convert import generate_all

        generate_all(args.problems_dir)
    elif args.command == "generate-inputs":
        import importlib.util
        from pathlib import Path

        problems_path = Path(args.problems_dir)
        count = 0
        for problem_dir in sorted(problems_path.iterdir()):
            datagen_path = problem_dir / "datagen.py"
            if not datagen_path.exists():
                continue
            # Run datagen.py as __main__ so run_datagen() executes.
            import runpy
            print(f"  {problem_dir.name}: ", end="", file=sys.stderr)
            runpy.run_path(str(datagen_path), run_name="__main__")
            count += 1
        print(f"Generated inputs for {count} problems", file=sys.stderr)


if __name__ == "__main__":
    main()
