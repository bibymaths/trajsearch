"""Boolean deciders for ``frechet(Q, P) <= delta`` (private research spike).

Nothing here is exported or used by the search; it exists to measure whether a
bit-parallel decider could replace the value DP in the rerank. All kernels take
contiguous float64 arrays of shape ``(T, D)`` and ``(T', D)`` and a float ``delta``.

Closeness is ``close(i, j) = sqrt(sum_d (q[i, d] - p[j, d]) ** 2) <= delta`` with the
same float64 operations, in the same order, as `trajsearch.frechet.numba._pair`. The
value DP returns one of these local values (it only takes max and min of them), and
``frechet <= delta`` holds exactly when some monotone coupling uses only close cells,
so the deciders agree with ``_pair(Q, P) <= delta`` bit for bit, including at ``delta``
equal to the computed distance.

Bit layout: row ``i`` of the free space is an array of ``ceil(T' / 64)`` uint64 words;
column ``j`` is bit ``j & 63`` (least significant bit first) of word ``j >> 6``, so the
row read as one ``64 * words``-bit integer has column ``j`` at bit ``j``, and moving to
the right (``j + 1``) is moving to the more significant bit, which is the direction in
which addition carries travel. Bits at and above ``T'`` are always zero.

Derivation of the row update (``C`` = close bits of row ``i``, ``R'`` = reachable bits
of row ``i - 1``, ``R`` = reachable bits of row ``i``; all as big integers):

    R(i, j) = C(j) and (R'(j) or R'(j - 1) or R(i, j - 1))

Let the entry bits be ``E = C & (R' | (R' << 1))``: the close cells reachable from the
row below (straight up or diagonally). Then ``R(i, j) = C(j) and (E(j) or R(i, j - 1))``,
whose solution is: bit ``j`` is set iff ``C`` holds on every column of some ``[e, j]``
with ``E(e)`` set (induction on ``j``). In other words, within each maximal run
``[a, b]`` of set bits of ``C``, ``R`` is ``[e1, b]`` where ``e1`` is the lowest entry
bit of the run, and empty if the run has no entry bit.

Claim: ``R = C & (((C + E) ^ C) | E)``. Since ``E`` is a subset of ``C``, adding ``E`` to
``C`` only touches runs that contain an entry bit, and runs are independent (the bit
after a run is a zero of ``C`` and of ``E``, so a carry leaving a run stops there). In a
run ``[a, b]`` with entry bits ``e1 < e2 < ...``: below ``e1`` nothing changes; at
``e1``, ``1 + 1`` gives ``0`` carry ``1``; above it every column has ``C = 1`` and a
carry in, so it becomes ``0`` (non-entry: ``1 + 0 + 1``) or ``1`` (entry: ``1 + 1 + 1``),
carry ``1``; the carry finally sets bit ``b + 1``. Hence ``(C + E) ^ C`` is ``1`` on
``e1``, on the non-entry bits of ``(e1, b]`` and on ``b + 1``; or-ing ``E`` fills in the
entry bits, giving ``[e1, b + 1]``; and-ing ``C`` drops ``b + 1``. That is ``[e1, b]``.

Row 0 is the same update with ``E`` = bit 0 of ``C`` (the only start is ``(0, 0)``).
Across words, ``<< 1`` brings bit 63 of word ``w - 1`` into bit 0 of word ``w``, and the
addition is done word by word with the carry out of word ``w - 1`` added into word
``w``, which is exactly big-integer addition. Once a row is all zero every later row is
zero, so the answer is ``False``; otherwise it is bit ``T' - 1`` of the last row.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - package dependency normally supplies this
    njit = None


if njit is not None:
    # Everything below is Numba-compiled, which coverage cannot trace; the block is
    # excluded from coverage by the existing ``if njit is not None:`` rule in
    # pyproject.toml, as in trajsearch.frechet.numba.

    _ZERO = np.uint64(0)
    _ONE = np.uint64(1)
    _TOP = np.uint64(63)

    @njit(cache=True, inline="always")  # type: ignore[untyped-decorator]
    def _is_close(query: np.ndarray, trajectory: np.ndarray, i: int, j: int, delta: float) -> bool:
        total = 0.0
        for d in range(query.shape[1]):
            diff = query[i, d] - trajectory[j, d]
            total += diff * diff
        return bool(np.sqrt(total) <= delta)

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _decide_reference(query: np.ndarray, trajectory: np.ndarray, delta: float) -> bool:
        # Plain Boolean DP over the whole free space, no early exit.
        rows, columns = query.shape[0], trajectory.shape[0]
        previous = np.zeros(columns, dtype=np.bool_)
        current = np.zeros(columns, dtype=np.bool_)
        for i in range(rows):
            for j in range(columns):
                if i == 0 and j == 0:
                    reach = True
                elif i == 0:
                    reach = current[j - 1]
                elif j == 0:
                    reach = previous[0]
                else:
                    reach = previous[j] or previous[j - 1] or current[j - 1]
                current[j] = reach and _is_close(query, trajectory, i, j, delta)
            previous, current = current, previous
        return bool(previous[columns - 1])

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _close_bits(query: np.ndarray, trajectory: np.ndarray, delta: float) -> np.ndarray:
        # The full O(T * T' * D) distance pass, packed into (T, ceil(T' / 64)) words.
        rows, columns = query.shape[0], trajectory.shape[0]
        words = (columns + 63) >> 6
        output = np.zeros((rows, words), dtype=np.uint64)
        for i in range(rows):
            for w in range(words):
                start = w << 6
                stop = min(start + 64, columns)
                acc = _ZERO
                for j in range(start, stop):
                    if _is_close(query, trajectory, i, j, delta):
                        acc |= _ONE << np.uint64(j - start)
                output[i, w] = acc
        return output

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _square_threshold(delta: float) -> float:
        # The largest float64 x >= 0 with np.sqrt(x) <= delta. np.sqrt is correctly
        # rounded, hence monotone, so {x >= 0 : sqrt(x) <= delta} is [0, t] and
        # ``sqrt(total) <= delta`` is exactly ``total <= t``: no sqrt per cell.
        if not delta >= 0.0:  # negative or NaN: no distance (>= 0) is <= delta
            return -1.0
        if delta == np.inf:
            return float(np.inf)
        x = delta * delta
        while x > 0.0 and np.sqrt(x) > delta:
            x = np.nextafter(x, -np.inf)
        while np.sqrt(np.nextafter(x, np.inf)) <= delta:
            x = np.nextafter(x, np.inf)
        return x

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _close_bits_fast(query: np.ndarray, trajectory: np.ndarray, delta: float) -> np.ndarray:
        # The same bits as _close_bits from a vectorisable pass: squared distances of a
        # whole row are summed per dimension in _pair's order (0.0 + d0^2 + d1^2 ...)
        # over a transposed copy, compared with _square_threshold(delta), and packed
        # without branches.
        rows, columns = query.shape[0], trajectory.shape[0]
        words = (columns + 63) >> 6
        limit = _square_threshold(delta)
        points = np.ascontiguousarray(trajectory.T)
        totals = np.empty(columns, dtype=np.float64)
        output = np.zeros((rows, words), dtype=np.uint64)
        for i in range(rows):
            totals[:] = 0.0
            for d in range(query.shape[1]):
                value = query[i, d]
                for j in range(columns):
                    diff = value - points[d, j]
                    totals[j] += diff * diff
            for w in range(words):
                start = w << 6
                stop = min(start + 64, columns)
                acc = _ZERO
                for j in range(start, stop):
                    acc |= np.uint64(totals[j] <= limit) << np.uint64(j - start)
                output[i, w] = acc
        return output

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _close_bits_sorted_1d(
        query: np.ndarray, trajectory: np.ndarray, order: np.ndarray, delta: float
    ) -> np.ndarray:
        # 1-D only. ``order`` is np.argsort(trajectory[:, 0]). fl(q - p) is monotone in
        # p, and so are its square and square root, so the close values form one
        # contiguous range of the sorted values, found by two binary searches with the
        # exact closeness test; the matching columns are then set one by one.
        rows, columns = query.shape[0], trajectory.shape[0]
        words = (columns + 63) >> 6
        values = trajectory[order, 0]
        output = np.zeros((rows, words), dtype=np.uint64)
        if not delta >= 0.0:  # negative or NaN: nothing is close
            return output
        for i in range(rows):
            q = query[i, 0]
            # lower: first k with values[k] >= q or close (monotone False -> True)
            low, high = 0, columns
            while low < high:
                mid = (low + high) >> 1
                diff = q - values[mid]
                if values[mid] >= q or np.sqrt(diff * diff) <= delta:
                    high = mid
                else:
                    low = mid + 1
            lower = low
            # upper: first k with values[k] > q and not close (monotone False -> True)
            low, high = lower, columns
            while low < high:
                mid = (low + high) >> 1
                diff = q - values[mid]
                if values[mid] > q and not np.sqrt(diff * diff) <= delta:
                    high = mid
                else:
                    low = mid + 1
            for k in range(lower, low):
                j = order[k]
                output[i, j >> 6] |= _ONE << np.uint64(j & 63)
        return output

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _decide_bits(close: np.ndarray, columns: int) -> bool:
        # The bit DP alone over precomputed close bits (see the module docstring).
        rows, words = close.shape
        previous = np.zeros(words, dtype=np.uint64)
        current = np.zeros(words, dtype=np.uint64)
        for i in range(rows):
            carry = _ZERO
            shift_in = _ZERO
            alive = _ZERO
            for w in range(words):
                c = close[i, w]
                if i == 0:
                    entry = _ONE if w == 0 else _ZERO
                    r = _ZERO
                else:
                    r = previous[w]
                    entry = r | (r << _ONE) | shift_in
                e = c & entry
                partial = c + e
                overflow = partial < c
                total = partial + carry
                overflow = overflow or total < partial
                carry = _ONE if overflow else _ZERO
                out = c & ((total ^ c) | e)
                current[w] = out
                alive |= out
                shift_in = r >> _TOP
            if alive == _ZERO:
                return False
            previous, current = current, previous
        last = columns - 1
        return bool((previous[last >> 6] >> np.uint64(last & 63)) & _ONE)

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _decide_bitparallel(query: np.ndarray, trajectory: np.ndarray, delta: float) -> bool:
        # The bit DP fused with a lazy distance pass. Row i only visits words from the
        # lowest non-zero word of row i - 1 (reachable bits never move left) up to the
        # last word that can still change. A word with no entry candidates and no
        # carry in is zero without computing any distance. Inside a word, columns below
        # the lowest entry candidate (when no carry comes in) are never reached, and
        # once a column is not close and no entry candidate lies above it the rest of
        # the word is unreachable, so those distances are skipped too; skipping them
        # is the same as treating them as not close, which leaves the result unchanged
        # (they hold no entry bit and generate no carry).
        rows, columns = query.shape[0], trajectory.shape[0]
        words = (columns + 63) >> 6
        previous = np.zeros(words, dtype=np.uint64)
        current = np.zeros(words, dtype=np.uint64)
        low, high = 0, 0  # non-zero words of the previous row lie in [low, high]
        for i in range(rows):
            carry = _ZERO
            shift_in = _ZERO
            new_low, new_high = -1, -1
            w = low
            while w < words:
                if i == 0:
                    r = _ZERO
                    entry = _ONE if w == 0 else _ZERO
                else:
                    r = previous[w] if w <= high else _ZERO
                    entry = r | (r << _ONE) | shift_in
                if entry == _ZERO and carry == _ZERO:
                    out = _ZERO
                    if w > high:
                        break
                else:
                    start = w << 6
                    width = min(64, columns - start)
                    first = 0
                    if carry == _ZERO:
                        lowest = entry & (~entry + _ONE)
                        first = int(np.log2(np.float64(lowest)))
                    c = _ZERO
                    for b in range(first, width):
                        if _is_close(query, trajectory, i, start + b, delta):
                            c |= _ONE << np.uint64(b)
                        elif ((entry >> np.uint64(b)) >> _ONE) == _ZERO:
                            break
                    e = c & entry
                    partial = c + e
                    overflow = partial < c
                    total = partial + carry
                    overflow = overflow or total < partial
                    carry = _ONE if overflow else _ZERO
                    out = c & ((total ^ c) | e)
                current[w] = out
                if out != _ZERO:
                    if new_low < 0:
                        new_low = w
                    new_high = w
                shift_in = r >> _TOP
                w += 1
            if new_high < 0:
                return False
            low, high = new_low, new_high
            previous, current = current, previous
        last = columns - 1
        word = last >> 6
        if word < low or word > high:
            return False
        return bool((previous[word] >> np.uint64(last & 63)) & _ONE)
