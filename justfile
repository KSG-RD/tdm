set shell := ["bash", "-euo", "pipefail", "-c"]

uv := "uv"

# List the recipes
default:
    @just --list

# Format the code, writing changes
fmt:
    {{uv}} run ruff format .

# Check formatting, lint and types (writes nothing)
lint:
    {{uv}} run ruff format --check .
    {{uv}} run ruff check .
    {{uv}} run ty check

# Run the test suite (committed cases only, no corpus needed)
test:
    {{uv}} run pytest

# Everything CI runs (lint, then tests)
ci: lint
    @just test

# Run the corpus tests against EXTRA_TEST_DATA (defaults to the committed cases)
test-corpus corpus="./tests/data":
    EXTRA_TEST_DATA="$PWD/{{corpus}}" {{uv}} run pytest -m corpus -q

# Run the benchmarks, gated against comparable bench/ records
bench:
    TDMTEST_BENCH_BASELINE=$PWD/bench \
        {{uv}} run pytest -m benchmark --benchmark-json=$PWD/bench/last.json

# Run the benchmarks and write a new bench/ record
bench-record:
    TDMTEST_BENCH_RECORD=1 \
        {{uv}} run pytest -m benchmark --benchmark-json=$PWD/bench/last.json

# Clear run-identifying metadata from committed cases (dates, device serials)
scrub:
    {{uv}} run python scripts/fixtures/scrub_metadata.py tests/data --apply

# Remove build and cache artefacts
clean:
    rm -f bench/last.json
    rm -rf dist build .ruff_cache .pytest_cache
    find . -name __pycache__ -type d -prune -exec rm -rf {} +
