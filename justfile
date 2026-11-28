# Developer tasks. Run `just` (or `uv run just`) to list them.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# List available recipes
default:
    @just --list

# Build the HTML docs into docs/build/html
docs:
    uv run sphinx-build -b html docs/source docs/build/html

# Clean build: delete docs/build and the generated API stub pages first
docs-clean:
    uv run python -c "import shutil; shutil.rmtree('docs/build', ignore_errors=True); shutil.rmtree('docs/source/api', ignore_errors=True)"
    just docs

# Run the same static type analysis in CI as the editor
typecheck:
    uv run pyright
