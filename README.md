# SASS-Bench

Hardware-grounded benchmark for execution prediction on NVIDIA GPU assembly (SASS).

Given a compiled SASS kernel, launch configuration, raw inputs, and a list of
checkpoint queries, a model must predict exact `uint32` register values at
specified instructions and the bit-pattern of the final output buffers.
Ground truth is captured from a Blackwell `sm_120` GPU via NVBit dynamic
binary instrumentation. The initial release is 50 kernels with 2--3 input-regime
variants each (135 items total) spanning six families: classical SIMT,
specialized numerics and packing, TMA address swizzles, address generation,
multi-CTA protocols, and inference-style microkernels.

- **Paper**: see `paper.pdf` in this repo (NeurIPS 2026 Evaluations & Datasets Track submission, anonymized).
- **Dataset**: <https://huggingface.co/datasets/anon-neurips-ed-3552/sass-bench> (corpus + agent responses + full per-item scoring data)
- **License**: Apache-2.0 (code), CC-BY-4.0 (data and ground truth), BSD 3-Clause (NVBit-derived components in `extractor/`).

## For reviewers: 5-minute reproduction

The slim scoring DB and CSV summaries needed to reproduce every inline number
in the paper are shipped in this repo (`scoring/`); you do not need to pull
the HF dataset for paper-table verification.

```bash
# 1. Install pixi: https://pixi.sh/latest/installation/
git clone https://github.com/anon-neurips-2026-ed-3552/sass-bench
cd sass-bench

# 2. Install the paper-only env (skips CUDA / NVBit; ~3-5 minutes)
pixi install -e paper

# 3. Place the shipped slim DB where the SSOT pipeline expects it
mkdir -p results
cp scoring/bench_slim.db results/bench.db

# 4. Reproduce every inline number from the paper
pixi run -e paper python tools/data/export_data.py
pixi run -e paper python tools/data/compute_paper_numbers.py
# -> tools/data/paper_numbers.tex  (open and compare to inline numbers in paper.pdf)
```

That's it — total ~5 to 10 minutes on first run, mostly waiting for `pixi`
to install the env. The shipped `paper.pdf` at the repo root is the
canonical paper PDF; `tools/data/paper_numbers.tex` is the regenerated
SSOT macro file you compare against. To dig into individual agent
conversations or raw responses, see [Quickstart › Pull the dataset](#1-environment-setup)
below for the HF dataset download path.

## What's in this repo

```
src/sass_bench/        Python evaluation harness + scoring tool
extractor/             NVBit C++ extractor for ground-truth capture
scripts/               Helper scripts (validation, rescoring, leaderboard export)
configs/               18 paper-relevant model configurations (sanitized)
prompts/               System prompt source files (raw-llm and llm-with-python)
knowledge/             Hardware-semantics primer used by the §5.5 ablation
docs/rfc/              Normative RFCs governing benchmark item format and run
                       configuration schema
problems/              Per-problem CUDA source, datagen, manifest, plus
                       per-variant input.bin / raw.jsonl / outputs.bin /
                       generated full.json for all 135 items (sufficient
                       for offline rescoring without the HF dataset)
scoring/               Slim SQLite DB (filtered to 18 paper configs, ~1.8 MB)
                       and consolidated CSV summaries — sufficient to
                       reproduce every paper-table number without pulling
                       the HF dataset
paper.pdf              The submission PDF
croissant.json         NeurIPS 2026 E&D Croissant 1.0 metadata
DATASHEET.md           Datasheet for Datasets (Gebru et al.)
LICENSE-Apache-2.0
LICENSE-CC-BY-4.0
LICENSE-BSD-3-Clause
```

The archived agent responses (per-config response tarballs) live in the
Hugging Face dataset; per-variant `agent.json` / `variant.json` (the agent-
facing prompt payload, derivable from the shipped manifests) is also on HF.

## Quickstart

### 1. Environment setup

The project uses [pixi](https://pixi.sh/) to manage dependencies.

```bash
# Install pixi if you don't have it: https://pixi.sh/latest/installation/
pixi install -e paper       # macOS / Linux without GPU: paper-side env (analysis, compile)
pixi install                # Linux + sm_120 GPU: full env including CUDA Toolkit
```

The CUDA toolchain is gated to `linux-64` so macOS contributors can work on
the paper / analysis side without trying to install GPU toolchains.

### 2. Pull the dataset

```bash
# Either clone via git-lfs:
git clone https://huggingface.co/datasets/anon-neurips-ed-3552/sass-bench data
# Or use the HF CLI:
huggingface-cli download anon-neurips-ed-3552/sass-bench --repo-type dataset --local-dir data
```

Extract per-variant data into the local `problems/` tree, and unpack archived
responses into `results/`:

```bash
cp -r data/problems/* problems/
mkdir -p results
for f in data/responses/*.tar.gz; do tar -xzf "$f" -C results; done
cp data/scoring/bench_slim.db results/bench.db
```

### 3. Reproduce paper numbers (no API calls required)

Every inline number in the paper is computed by `compute_paper_numbers.py`
from the archived raw responses + the slim scoring DB:

```bash
pixi run -e paper python tools/data/export_data.py
pixi run -e paper python tools/data/compute_paper_numbers.py
```

### 4. Run a model end-to-end

Edit a config under `configs/` to fill in your `<PROVIDER>_BASE_URL` and set
the corresponding `<PROVIDER>_API_KEY` env var, then:

```bash
just run configs/gpt-5.5.toml                          # full corpus
just run configs/gpt-5.5.toml --problem 016            # single problem
just run configs/gpt-5.5.toml --problem "0[1-2][0-9]"  # regex filter
```

Scoring happens automatically; per-item agent responses land in
`results/<config-name>/<run-uuid>/raw/`.

### 5. Re-score archived responses against new ground truth

If you regenerate ground truth (e.g., after editing a `problem.toml`),
`just generate` rebuilds the `full.json` items, and:

```bash
pixi run python scripts/rescore_with_new_gt.py SASS-BENCH-027-publish-poll-alias
```

re-walks every (run, item) row whose problem matches and rewrites the score
columns in `bench.db`.

## Adding a kernel to the corpus

Three steps (`§3.4` of the paper):

1. **Draft a CUDA source kernel** under `problems/SASS-BENCH-NNN-<name>/kernel.cu` plus a `datagen.py` that emits deterministic input tensors.
2. **Run the extractor** on `sm_120` hardware to capture per-instruction register checkpoints and final output buffers (`just extract SASS-BENCH-NNN-<name> <variant>`).
3. **Author a TOML manifest** (`problem.toml`) listing checkpoint queries (instruction index, register, thread context) and per-array ULP tolerances.

Pull requests merge into versioned releases without invalidating earlier scores.

## Citation

```bibtex
@inproceedings{sassbench2026,
  title     = {{SASS-Bench}: Hardware-Grounded GPU Execution Prediction on NVIDIA Assembly},
  author    = {Anonymous Authors},
  booktitle = {NeurIPS 2026 Evaluations \& Datasets Track},
  year      = {2026}
}
```

## Maintenance

Versioned releases on this repository. Per-release probe corrections, periodic
re-extraction to catch driver/toolchain drift, and extension to new
architectures and kernel families are released as new versions. Kernel
contributions via pull request join versioned releases without invalidating
earlier scores.
