# numba-cuda Pipeline

`numba-cuda` is a demo package that shows how to ship a CUDA-backed Python
extension through both PyPI and Conda from one repository.

The project focuses on three release concerns:

1. Building wheels for Python 3.9 through 3.12 on Linux and Windows for two
   CUDA tracks.
2. Running packaging gates on pull requests so broken artifacts are caught
   before release day.
3. Using the Python stable ABI so one compiled wheel can support multiple
   Python versions.

## Layout

- `pyproject.toml`: Python packaging metadata and scikit-build-core settings.
- `CMakeLists.txt`: CUDA extension build recipe.
- `.github/workflows/release.yml`: Tagged release automation for PyPI and Conda.
- `.github/workflows/pr-checks.yml`: PR packaging validation.
- `conda-recipe/meta.yaml`: Conda package recipe.
- `numba_cuda/`: Python package and compiled CUDA extension source.

## Local build

```bash
python -m pip install build
python -m build --wheel
```

Building the extension requires a CUDA toolkit installation that provides
`nvcc`.
