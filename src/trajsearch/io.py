"""Array file helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_array(path: str | Path, *, mmap: bool = False) -> np.ndarray:
    """Load an array from ``.npy``, or the first array from ``.npz``.

    Args:
        path: File path.
        mmap: Memory-map ``.npy`` files read-only.

    Returns:
        The array. Pickled objects are never loaded.

    Raises:
        ValueError: If the suffix is unsupported or an ``.npz`` file is empty.
    """
    location = Path(path)
    if location.suffix == ".npy":
        return np.load(location, mmap_mode="r" if mmap else None, allow_pickle=False)
    if location.suffix == ".npz":
        archive = np.load(location, allow_pickle=False)
        if not archive.files:
            archive.close()
            raise ValueError(f"{location} contains no arrays")
        result = np.ascontiguousarray(archive[archive.files[0]])
        archive.close()
        return result
    raise ValueError("only .npy and .npz files are supported")
