# SASS-Bench task runner

set shell := ["env", "-u", "XDG_RUNTIME_DIR", "bash", "-euo", "pipefail", "-c"]
set unstable
set dotenv-load
set positional-arguments  # expose recipe args as "$@" so quoted regex/glob args survive the shell expansion

root := justfile_dir()

# NVBit release URL
nvbit_url := "https://github.com/NVlabs/NVBit/releases/download/v1.7.7.3/nvbit-Linux-x86_64-1.7.7.3.tar.bz2"

# Default recipe
default:
    @just --list

[private]
[script("bash")]
_require cmd:
    if ! command -v "{{cmd}}" >/dev/null 2>&1; then
        echo "Missing required command: {{cmd}}" >&2
        exit 1
    fi

[private]
[script("bash")]
_detect-gpu-arch:
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "Missing required command: nvidia-smi" >&2
        exit 1
    fi
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.'

[private]
[script("bash")]
_run-web script:
    cd "{{root}}/web"
    bun run "{{script}}"

# === Setup ===

# Full local setup: download NVBit, build extractor, build kernels, generate inputs + items
[group("setup")]
setup: setup-nvbit setup-extractor setup-kernels setup-data
    @echo "Setup complete. Run 'just run <config>' to evaluate."

# Download and extract NVBit (skipped if already present)
[group("setup")]
[script("bash")]
setup-nvbit: (_require "curl") (_require "tar") (_require "mktemp")
    if [ -f nvbit/core/libnvbit.a ]; then
        echo "NVBit already installed, skipping."
        exit 0
    fi

    archive="$($(command -v mktemp) /tmp/nvbit.XXXXXX.tar.bz2)"
    trap 'rm -f "$archive"' EXIT

    echo "Downloading NVBit..."
    curl -fSL "{{nvbit_url}}" -o "$archive"
    echo "Extracting to nvbit/..."
    rm -rf nvbit
    mkdir -p nvbit
    tar xjf "$archive" -C nvbit --strip-components=1
    echo "NVBit installed at nvbit/"

# Build the NVBit extractor tool
[group("setup")]
[script("bash")]
setup-extractor arch='': setup-nvbit (_require "pixi")
    arch="{{arch}}"
    if [ -z "${arch}" ]; then
        arch="$(just _detect-gpu-arch)"
    fi
    echo "Building extractor for sm_${arch}..."
    mkdir -p extractor/build
    cd extractor/build
    pixi run cmake .. -DNVBIT_ARCH="${arch}"
    pixi run cmake --build . -j"$(nproc)"
    echo "Extractor built at extractor/build/extractor.so"

# Build all problem kernels
[group("setup")]
[script("bash")]
setup-kernels arch='': (_require "pixi")
    arch="{{arch}}"
    if [ -z "${arch}" ]; then
        arch="$(just _detect-gpu-arch)"
    fi
    shopt -s nullglob
    for dir in problems/SASS-BENCH-*/; do
        if [ ! -f "${dir}CMakeLists.txt" ]; then
            continue
        fi
        name="$(basename "$dir")"
        echo "Building ${name} for sm_${arch}..."
        mkdir -p "${dir}build"
        pushd "${dir}build" >/dev/null
        pixi run cmake .. -DKERNEL_ARCH="${arch}"
        pixi run cmake --build . -j"$(nproc)"
        popd >/dev/null
    done
    echo "All kernels built"

# Build a single problem kernel
[group("setup")]
[script("bash")]
build problem arch='': (_require "pixi")
    dir="problems/{{problem}}"
    if [ ! -f "${dir}/CMakeLists.txt" ]; then
        echo "Missing problem build file: ${dir}/CMakeLists.txt" >&2
        exit 1
    fi

    arch="{{arch}}"
    if [ -z "${arch}" ]; then
        arch="$(just _detect-gpu-arch)"
    fi
    echo "Building {{problem}} for sm_${arch}..."
    mkdir -p "${dir}/build"
    pushd "${dir}/build" >/dev/null
    pixi run cmake .. -DKERNEL_ARCH="${arch}"
    pixi run cmake --build . -j"$(nproc)"
    popd >/dev/null

# Generate inputs, run extraction, and build benchmark items
[group("setup")]
[script("bash")]
setup-data: (_require "pixi")
    echo "Generating inputs..."
    pixi run sass-bench generate-inputs problems
    echo ""
    echo "Running NVBit extraction for each variant..."
    shopt -s nullglob
    for dir in problems/SASS-BENCH-*/; do
        name="$(basename "$dir")"
        if [ ! -f "${dir}problem.toml" ]; then
            continue
        fi
        if [ ! -f "${dir}build/kernel" ]; then
            echo "  SKIP ${name}: no kernel binary (run 'just setup-kernels' first)"
            continue
        fi

        for vdir in "${dir}"*/; do
            vname="$(basename "$vdir")"
            if [ ! -f "${vdir}input.bin" ]; then
                continue
            fi

            log_file="${vdir}extract.log"
            echo "  Extracting ${name}/${vname}..."
            if ! just extract "${name}" "${vname}" >"${log_file}" 2>&1; then
                echo "  FAIL ${name}/${vname}: see ${log_file}" >&2
                exit 1
            fi
        done
    done
    echo ""
    echo "Generating benchmark items..."
    just generate
    echo "All data generated"

# === Python package ===

# Install the sass-bench package in development mode
[group("python")]
install:
    pixi install

# Run sass-bench CLI
[group("python")]
bench *args: (_require "pixi")
    pixi run sass-bench {{args}}

# Run evaluation
[group("python")]
run config *args: (_require "pixi")
    pixi run sass-bench run "$@"

# Dry run: validate config and print first prompt
[group("python")]
dry-run config: (_require "pixi")
    pixi run sass-bench run --dry-run {{config}}

# Retry server-errored items (items with no valid score in DB)
[group("python")]
retry config *args: (_require "pixi")
    pixi run sass-bench run --retry {{config}} {{args}}

# Generate best-of consolidated report from DB
[group("python")]
report config: (_require "pixi")
    pixi run sass-bench report {{config}}

# Offline scoring
[group("python")]
score raw_dir gt_dir output: (_require "pixi")
    pixi run sass-bench score {{raw_dir}} {{gt_dir}} -o {{output}}

# Generate full.json + agent.json from problem directories per [[ADR-0002]]
[group("python")]
generate: (_require "pixi")
    pixi run sass-bench generate problems

# Prepare agent variant from full variant (legacy flat layout)
[group("python")]
prepare full_dir output_dir: (_require "pixi")
    pixi run sass-bench prepare {{full_dir}} -o {{output_dir}}

# === Tests ===

# Run tests
[group("test")]
test *args: (_require "pixi")
    pixi run -e test pytest tests/ {{args}}

# === Extractor (NVBit) ===

# Detect GPU SM architecture
[group("extractor")]
[script("bash")]
detect-gpu:
    arch="$(just _detect-gpu-arch)"
    echo "sm_${arch}"

# Run NVBit extraction for a single problem variant
[group("extractor")]
[script("bash")]
extract problem variant: (_require "pixi")
    dir="problems/{{problem}}"
    vdir="${dir}/{{variant}}"

    if [ ! -f "${dir}/problem.toml" ]; then
        echo "Missing problem definition: ${dir}/problem.toml" >&2
        exit 1
    fi
    if [ ! -f "${dir}/build/kernel" ]; then
        echo "Missing kernel binary: ${dir}/build/kernel" >&2
        exit 1
    fi
    if [ ! -f "${vdir}/input.bin" ]; then
        echo "Missing variant input: ${vdir}/input.bin" >&2
        exit 1
    fi

    eval "$(pixi run python scripts/extract_env.py "${dir}/problem.toml")"
    echo "Extracting {{problem}}/{{variant}}..."
    # Clear outputs.bin before run so append mode starts fresh
    rm -f "${vdir}/outputs.bin"
    pixi run env \
        ACK_CTX_INIT_LIMITATION=1 \
        PROBE_SPEC="${PROBE_SPEC}" \
        TARGET_CTA_X="${TARGET_CTA_X}" \
        TARGET_CTA_Y="${TARGET_CTA_Y}" \
        TARGET_CTA_Z="${TARGET_CTA_Z}" \
        TARGET_WARP="${TARGET_WARP}" \
        DUMP_OUTPUTS="${DUMP_OUTPUTS}" \
        CAPTURE_OUTPUT_FILE="${vdir}/outputs.bin" \
        OUTPUT_FILE="${vdir}/raw.jsonl" \
        LD_PRELOAD=extractor/build/extractor.so \
        "${dir}/build/kernel" "${vdir}/input.bin"
    pixi run python scripts/sort_raw_jsonl.py "${vdir}/raw.jsonl"

# === Web Dashboard per [[ADR-0007]] ===

# Start the Next.js dashboard dev server
[group("web")]
web: (_require "bun")
    just _run-web dev

# Build the Next.js dashboard
[group("web")]
web-build: (_require "bun")
    just _run-web build

# Start the Next.js production server
[group("web")]
web-start: web-build (_require "bun")
    just _run-web start

# Install web dashboard dependencies
[group("web")]
web-install: (_require "bun")
    cd web && bun install

# === Paper ===

# Build a manuscript PDF with tectonic.
# Usage:
#   just paper                 # builds manuscript/main.tex
#   just paper main_v2.tex     # builds manuscript/main_v2.tex
[group("paper")]
paper target="main.tex": (_require "pixi")
    cd manuscript && pixi exec -s tectonic tectonic {{target}}

# Reproduce every paper number from results/bench.db: export CSVs, compute
# SSOT (paper_numbers.json + paper_numbers.tex + auto-generated table bodies),
# regenerate figures, then build the manuscript.
[group("paper")]
paper-repro target="main_v2.tex": (_require "pixi")
    pixi run -e paper python manuscript/data/export_data.py
    pixi run -e paper python manuscript/data/compute_paper_numbers.py
    for f in manuscript/figures/fig_*.py; do pixi run -e paper python "$f"; done
    cd manuscript && pixi run -e paper tectonic {{target}}

# === Governance ===

# Validate variant.json bit-pattern encoding per [[ADR-0003]] and [[ADR-0008]]
[group("governance")]
validate-variants: (_require "pixi")
    pixi run python scripts/validate_variants.py

# Check governance artifacts and variant encoding
[group("governance")]
check: (_require "govctl") validate-variants
    govctl check

# Render governance docs
[group("governance")]
render: (_require "govctl")
    govctl render

# Show governance status
[group("governance")]
status: (_require "govctl")
    govctl status
