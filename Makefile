.PHONY: setup lint test eval serve loadtest

setup:
	uv sync

lint: setup
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test: setup
	uv run pytest

eval: setup
	uv run costproxy eval --check

serve: setup
	uv run costproxy serve

# Drive the running server; start `make serve` in another terminal first.
REQUESTS ?= 500
CONCURRENCY ?= 20
loadtest: setup
	uv run python load/loadtest.py --requests $(REQUESTS) --concurrency $(CONCURRENCY)
