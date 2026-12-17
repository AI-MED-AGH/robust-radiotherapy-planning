# SETUP

This file serves as a short guide on how to set up the environment for using this repository and for contribution.

## Installing Dependencies

This project uses `uv` to manage dependencies. In order to properly use the project and contribute, it should be installed through Windows PowerShell:

```sh
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Use uv to sync the `.venv` directory or a Python installation with [uv.lock](../uv.lock).

1. Sync to a virtual environment.

   ```sh
   uv sync --python python
   ```

2. Sync directly to Python.

   ```sh
   uv pip sync pyproject.toml --python python --system
   ```

**IMPORTANT**

Sync to a virtual environment when using conda. Syncing directly to Python can remove conda-specific packages and break the conda environment.

The default PyTorch installation uses the CPU. Add `--extra gpu` to install the CUDA 12.8 build for GPU workloads.

1. Sync to a virtual environment.

   ```sh
   uv sync --python python --extra gpu
   ```

2. Sync directly to Python.

   ```sh
   uv pip sync pyproject.toml --python python --system --extra gpu
   ```

**IMPORTANT**

Sync again whenever the project dependencies change.

## Adding Dependencies

Use pip or uv's pip interface to find a working version before adding a dependency to the project.

```sh
uv add "<package_name>>=<lower_bound>,<<upper_bound>"
```

- `<package_name>` is the package to add.
- `<lower_bound>` is the lowest version verified to work.
- `<upper_bound>` is the next major version. Specify this bound even if that version has yet to be released, since major releases can introduce breaking changes.

For example, add NumPy with these version bounds.

```sh
uv add "numpy>=2.4.4,<3.0.0"
```

## OpenTPS Dose Generation

For OpenTPS scenario planning, sync the Python 3.12 environment and follow the [robust dose workflow](robust_doses.md). It requires an explicit machine beam model, CT calibration, and planning objectives.

## Code Quality Tools

This project uses Ruff for formatting and linting and Mypy for type checking.

1. Check formatting.

   ```sh
   uv run ruff format --check
   ```

2. Apply formatting.

   ```sh
   uv run ruff format
   ```

3. Check for lint issues.

   ```sh
   uv run ruff check
   ```

4. Fix lint issues automatically where possible.

   ```sh
   uv run ruff check --fix
   ```

5. Check types.

   ```sh
   uv run mypy .
   ```

If you use the Visual Studio Code extensions for Ruff and Mypy, configure them to use the project settings in [pyproject.toml](../pyproject.toml).
