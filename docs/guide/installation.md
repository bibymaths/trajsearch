# Installation

The supported environment manager is `uv` and the supported Python versions are 3.11 and 3.12.

```bash
uv sync
```

Development and documentation dependencies:

```bash
uv sync --all-groups
```

The default installation uses CPU FAISS. GPU JAX is hardware- and CUDA-specific; install the matching JAX extra in a separate environment when required. Normal CI does not require a GPU.
