# Contributing

Thank you for contributing to `fourierror`.

## Development setup

Python 3.10 or newer is required. Clone the repository and install the development dependencies in editable mode:

```console
git clone https://github.com/scams-research/fourierror.git
cd fourierror
python -m pip install -e '.[dev]'
```

## Tests and checks

Run the test suite and type checker with:

```console
python -m pytest
python -m mypy
```

The pre-commit hooks run Ruff, Ruff Format, mypy, and the citation-version check. Run them against all files with:

```console
pre-commit run --all-files
```

## Documentation

Install the documentation dependencies and [pandoc](https://pandoc.org/installing.html), then build the docs:

```console
python -m pip install -e '.[docs]'
cd docs
make html SPHINXOPTS='-W --keep-going'
```

## Pull requests

Keep pull requests focused and include tests and documentation updates for user-facing changes. Explain the motivation for the change and list the checks you ran.
