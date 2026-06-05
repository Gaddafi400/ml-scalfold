.PHONY: help setup lint format typecheck test train evaluate clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup:  ## Install all deps from the lockfile
	uv sync --extra dev

lint:  ## Static lint checks (ruff)
	uv run ruff check .

format:  ## Auto-format code
	uv run ruff format .

typecheck:  ## Static type checks (mypy)
	uv run mypy

test:  ## Run the test suite
	uv run pytest

train:  ## Train the model
	uv run ml-train --config configs/train.yaml

evaluate:  ## Evaluate the trained model
	uv run ml-evaluate --config configs/train.yaml

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
