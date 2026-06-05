# ml-cookiecutter

A personal [cookiecutter](https://cookiecutter.readthedocs.io/) template for
reproducible ML projects. Stamps out the fully-configured `ml-scaffold` structure
in seconds — uv, src layout, ruff/mypy, pytest, a Makefile, and pre-commit hooks
(including the large-file guard and `nbstripout`) already wired.

## Use it

```bash
# install once
pip install cookiecutter        # or: uv tool install cookiecutter

# generate a new project (from a local clone)
cookiecutter path/to/ml-cookiecutter

# ...or straight from GitHub once you push it
cookiecutter gh:youruser/ml-cookiecutter
```

You'll be prompted for:

| Variable | Example | Used for |
|----------|---------|----------|
| `project_name` | `Churn Predictor` | human-readable name |
| `project_slug` | `churn-predictor` | repo / package dist name (auto-derived) |
| `module_name` | `churn_predictor` | importable Python package (auto-derived) |
| `author_name` | `Gaddafi` | `pyproject.toml` |
| `python_version` | `3.12` | `.python-version` |

After generation:

```bash
cd churn-predictor
uv sync --extra dev
uv run pre-commit install
make test && make train
```

## Why this over the official templates

`cookiecutter-data-science` and the FastAPI/Django templates are great to study,
but this one encodes *your* defaults so you stop re-deciding structure every time.
Consider [copier](https://copier.readthedocs.io/) instead if you want to push
template updates into already-generated projects later.
