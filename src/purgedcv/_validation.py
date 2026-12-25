"""Internal: shared input-validation helpers."""

from __future__ import annotations

import numpy as np

from ._typing import NDArrayAny


def _validate_integer(name: str, value: object, *, minimum: int) -> int:
    """Coerce ``value`` to an ``int`` of at least ``minimum``, or raise.

    ``bool`` is rejected explicitly: ``True`` and ``False`` are ``int``
    subclasses but are never meaningful split counts.

    Raises:
        TypeError: if ``value`` is not an integer.
        ValueError: if ``value`` is below ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    value_int = int(value)
    if value_int < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value_int}.")
    return value_int


def _contiguous_blocks(n_items: int, n_blocks: int) -> list[NDArrayAny]:
    """Partition ``range(n_items)`` into ``n_blocks`` contiguous position blocks.

    The first ``n_items % n_blocks`` blocks get one extra item, so block
    sizes differ by at most one. PurgedKFold, CombinatorialPurgedCV,
    ``reconstruct_paths`` and the PBO estimator use this one layout.
    """
    block_size, remainder = divmod(n_items, n_blocks)
    cursor = 0
    blocks: list[NDArrayAny] = []
    for k in range(n_blocks):
        size = block_size + (1 if k < remainder else 0)
        blocks.append(np.arange(cursor, cursor + size, dtype=np.int64))
        cursor += size
    return blocks


def _validate_bars_per_year(bars_per_year: object) -> None:
    """Require ``bars_per_year`` to be a positive finite scalar number, or ``None``.

    ``None`` passes (the caller treats it as "already per-observation").
    Everything else must be a single real number: ``bool`` is rejected
    (``True``/``False`` are ``int`` subclasses but never a meaningful
    bars-per-year, matching `_validate_integer`), as are strings, arrays,
    and other non-scalar inputs, all with one consistent message rather than a
    leaked numpy ``TypeError`` or ambiguous-truth ``ValueError``.

    Raises:
        ValueError: if ``bars_per_year`` is not a positive finite scalar number.
    """
    if bars_per_year is None:
        return
    if isinstance(bars_per_year, bool) or not isinstance(
        bars_per_year, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"bars_per_year must be a positive finite number, got {type(bars_per_year).__name__}."
        )
    if not np.isfinite(bars_per_year) or bars_per_year <= 0:
        raise ValueError(f"bars_per_year must be a positive finite number, got {bars_per_year}.")


def _validate_positional_indices(
    name: str,
    indices: NDArrayAny,
    *,
    n_samples: int,
) -> NDArrayAny:
    """Validate a 1-D integer positional-index array.

    Negative positions are rejected even though ``pandas.iloc`` accepts
    them, because train/test index arrays are dataset positions, not Python
    slice syntax.

    Raises:
        TypeError: if ``indices`` is not integer-typed.
        ValueError: if ``indices`` is not 1-D or contains out-of-bounds
            positions.
    """
    arr = np.asarray(indices)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D positional index array.")
    if arr.size == 0:
        return arr.astype(np.int64, copy=False)
    if arr.dtype == np.dtype(bool) or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must contain integer positional indices.")
    negative = arr < 0
    if bool(np.any(negative)):
        first = int(np.flatnonzero(negative)[0])
        raise ValueError(f"{name} contains negative index {arr[first]} at position {first}.")
    too_large = arr >= n_samples
    if bool(np.any(too_large)):
        first = int(np.flatnonzero(too_large)[0])
        raise ValueError(
            f"{name} contains out-of-bounds index {arr[first]} at position {first}; "
            f"n_samples={n_samples}."
        )
    # Bounds are checked above, so a linear-time count finds duplicates
    # without the sort that np.unique needs. The cast is safe after the
    # bounds check, and numpy 1.x bincount rejects uint64 without it.
    if int(np.bincount(arr.astype(np.intp, copy=False), minlength=n_samples).max()) > 1:
        raise ValueError(f"{name} must not contain duplicate indices.")
    return arr


def _single_path_1d(name: str, values: object) -> NDArrayAny:
    """Coerce one return path to a 1-D float array.

    A ``(1, n)`` or ``(n, 1)`` array is flattened. Any other 2-D or higher
    input is rejected: flattening a ``(n_paths, n_obs)`` matrix would join
    several backtest paths into one series without an error.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim > 2 or (arr.ndim == 2 and 1 not in arr.shape):
        raise ValueError(
            f"{name} must be a 1-D series, got shape {arr.shape}; pass one path at a time."
        )
    flat: NDArrayAny = arr.ravel()
    return flat
