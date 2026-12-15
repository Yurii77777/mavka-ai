"""Interchangeable integer and byte operations. No scores, policy or vocabulary."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np


def _load(mode):
    if mode == "python":
        return None
    if mode not in ("auto", "c", "check"):
        raise ValueError("MAVKA_KERNELS must be auto, python, c or check")
    path = Path(__file__).resolve().parents[1] / "build" / "libmavka.dylib"
    try:
        lib = ct.CDLL(str(path))
        # Versioned symbols keep an outdated build from using a different ABI.
        columns, overlaps = lib.mavka_columns_v1, lib.mavka_overlaps_v1
    except (OSError, AttributeError) as exc:
        if mode == "auto":
            return None
        raise RuntimeError(f"Cannot load {path}. Run make build/libmavka.dylib") from exc

    def array(dtype, ndim=1, write=False):
        flags = ["C_CONTIGUOUS", "ALIGNED"]
        if write:
            flags.append("WRITEABLE")
        return np.ctypeslib.ndpointer(dtype, ndim=ndim, flags=flags)

    size = ct.c_size_t
    columns.argtypes = (array(np.int32), size, array(np.int64, write=True),
                        array(np.uint32, write=True), array(np.uint32, write=True))
    columns.restype = size
    overlaps.argtypes = (array(np.int32), size, array(np.uint64), array(np.uint8), size,
                         array(np.uint8), size, ct.c_char_p, size, array(np.uint32, 2, True))
    overlaps.restype = ct.c_int
    return lib


# A build alone does not opt a conversation into a different implementation.
MODE = os.environ.get("MAVKA_KERNELS", "python")
_LIB = _load(MODE)


def _vector(a, dtype):
    return (isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype == dtype
            and a.flags.c_contiguous and a.flags.aligned)


def _columns(ids):
    sorted_ids = np.sort(ids)
    if len(sorted_ids):
        first = np.concatenate(([True], sorted_ids[1:] != sorted_ids[:-1]))
        unique = sorted_ids[first]
    else:
        unique = sorted_ids
    inverse = np.searchsorted(unique, ids)
    if len(unique) <= np.iinfo(np.uint32).max:
        inverse = inverse.astype(np.uint32)
    return unique.astype(np.int64, copy=False), inverse


def columns(ids):
    """Return ascending unique ids and the position of every input occurrence."""
    n = len(ids)
    if _LIB is None or not _vector(ids, np.int32) or not 0 < n <= np.iinfo(np.int32).max:
        return _columns(ids)
    unique = np.empty(n, np.int64)
    inverse = np.empty(n, np.uint32)
    count = _LIB.mavka_columns_v1(ids, n, unique, inverse, np.empty(2 * n, np.uint32))
    if not count:  # only negative ids are outside the remaining native domain
        if MODE == "check" and not np.any(ids < 0):
            raise ArithmeticError("native graph rejected valid ids")
        return _columns(ids)
    unique = unique[:count]
    if MODE == "check":
        u, i = _columns(ids)
        if not np.array_equal(unique, u) or not np.array_equal(inverse, i):
            raise ArithmeticError("graph column mismatch")
    return unique, inverse


def _overlaps(rows, offsets, present, data, terms):
    offsets, present, data = map(memoryview, (offsets, present, data))
    counts = []
    for row in rows.tolist():
        if not 0 <= row < len(present) or not present[row]:
            return None
        start, stop = offsets[row], offsets[row + 1]
        if not start <= stop <= len(data) or stop - start > 0xffffffff:
            return None
        items = bytes(data[start:stop]).split(b"\0") if stop > start else ()
        if b"" in items:
            return None
        other = sum(item not in terms for item in items)
        counts.append((len(items) - other, other))
    return np.asarray(counts, np.uint32).reshape(-1, 2)


def overlaps(rows, offsets, present, data, terms):
    """Count shared and remaining members of packed sets. None requests ordinary lookup."""
    if not (_vector(rows, np.int32) and _vector(offsets, np.uint64)
            and _vector(present, np.uint8) and _vector(data, np.uint8)
            and len(offsets) == len(present) + 1
            and isinstance(terms, (set, frozenset))
            and all(isinstance(t, bytes) and t and b"\0" not in t for t in terms)):
        return None
    if _LIB is None:
        return _overlaps(rows, offsets, present, data, terms)
    query = b"".join(t + b"\0" for t in terms)
    counts = np.empty((len(rows), 2), np.uint32)
    if not _LIB.mavka_overlaps_v1(rows, len(rows), offsets, present, len(present),
                                 data, len(data), query, len(query), counts):
        counts = None
    if MODE == "check":
        expected = _overlaps(rows, offsets, present, data, terms)
        if not np.array_equal(counts, expected):
            raise ArithmeticError("packed set overlap mismatch")
    return counts
