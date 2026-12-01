&nbsp;

# Python Setup With uv

This guide describes the recommended setup for running the code examples with [`uv`](https://docs.astral.sh/uv/).

The project dependencies are listed in [`pyproject.toml`](../../pyproject.toml). `uv` creates a project-local virtual environment and installs these dependencies from [`pyproject.toml`](../../pyproject.toml), which keeps the book environment separate from your system Python installation.

&nbsp;

## Install uv

On macOS or Linux, install `uv` with:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows PowerShell, use:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

After installation, restart the terminal if the `uv` command is not found.

&nbsp;

## Create the Environment

From the [repository root](../../), run:

```bash
uv sync
```

This creates a `.venv` folder and installs the packages listed in [`pyproject.toml`](../../pyproject.toml).

If you want to include developer tools such as `pytest` and `ruff`, run:

```bash
uv sync --group dev
```

&nbsp;

## Run Notebooks and Scripts

Start JupyterLab with:

```bash
uv run jupyter lab
```

Run a Python script with:

```bash
uv run python path/to/script.py
```

Check the installed versions with:

```bash
uv run python -c "import numpy, scipy, sklearn, matplotlib, pandas, torch; print(numpy.__version__, scipy.__version__, sklearn.__version__, matplotlib.__version__, pandas.__version__, torch.__version__)"
```

&nbsp;

## Add Packages

For one-off experiments, add a package with:

```bash
uv add SomePackage
```

For development-only tools, use:

```bash
uv add --dev SomePackage
```

These commands update [`pyproject.toml`](../../pyproject.toml) so the environment remains reproducible.

&nbsp;

## Python Version

The project currently supports Python 3.10 through Python 3.14. But if you want to pin a local Python version for this repository, use, for example,

```bash
uv python pin 3.12
uv sync
```

This writes a `.python-version` file in the [repository root](../../) and recreates the environment with that Python version.
