.PHONY: code-style

code-style:
	uv run --locked pyright --warnings
	uv run --locked ruff check src tests
	uv run --locked ruff format --check src tests
