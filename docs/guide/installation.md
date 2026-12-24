# Installation

`trajsearch` supports Python 3.11, 3.12, 3.13 and 3.14.

```bash
pip install trajsearch
```

This installs CPU FAISS (`faiss-cpu`), JAX, Numba, NumPy, pandas and Matplotlib.

## GPU

For JAX on an NVIDIA GPU with CUDA 12:

```bash
pip install "trajsearch[gpu]"
```

The `use_gpu=True` option of `TrajectorySearch` moves the FAISS index to a GPU and needs a
FAISS GPU build (for example from conda-forge) instead of `faiss-cpu`. GPU support depends
on your hardware and drivers and is not tested in CI.

## From source

```bash
git clone https://github.com/bibymaths/trajsearch
cd trajsearch
uv sync --all-groups
```

`uv sync --all-groups` installs the development, documentation and benchmark tools as well.

## Verifying a release

Every GitHub release attaches the wheel, the source distribution, `SHA256SUMS` and a
CycloneDX SBOM. The distributions also carry build provenance attestations:

```bash
sha256sum --check SHA256SUMS
gh attestation verify trajsearch-*.whl --repo bibymaths/trajsearch
```
