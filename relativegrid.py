"""Pointwise relative-error palettes on a dyadic grid. Yihao WANG."""
import math
import struct
import numpy as np
from numcodecs.abc import Codec
from cloudfraction import _clouds
from maskedmoisture import _bitmap


def _intervals(limit, relative):
    lo = 0
    ends = []
    palette = []
    # Common intersection of all pointwise error intervals in a cluster.
    while lo <= limit:
        hi = min(limit, math.floor(lo * (1 + relative) / (1 - relative)))
        palette.append((lo * (1 + relative) + hi * (1 - relative)) * .5)
        ends.append(hi)
        lo = hi + 1
    return np.array(ends), np.array(palette)


class RelativeGrid(Codec):
    """Finite nonnegative single-level grids on a common binary lattice."""
    codec_id = "yihao.relative_grid.v1"

    def __init__(self, relative):
        self.relative = float(relative)
        if not .009 <= self.relative <= .10:
            raise ValueError("Unsupported tolerance")

    def encode(self, buf):
        x = np.asarray(buf)
        if x.dtype != np.float64 or x.ndim != 2 or not x.size or not 2 <= x.shape[0] <= 1024:
            raise ValueError("Expected a nonempty two-dimensional float64 grid")
        if not np.isfinite(x).all() or x.min() < 0:
            raise ValueError("Expected nonnegative values")
        emin = int(np.frexp(x.max())[1])
        for bits in range(0, 29):
            unit = np.ldexp(x, bits - emin)
            if np.array_equal(unit, np.rint(unit)):
                break
        else:
            raise ValueError("The grid needs more than 28 significant bits")
        h, w = x.shape
        limit = int(unit.max())
        ends, table = _intervals(limit, self.relative)
        q = np.searchsorted(ends, unit).astype(np.int32)
        mask = q > 0
        work = np.empty(x.size * 6 + 64, np.uint8)
        zeros = _bitmap(mask.astype(np.uint8), h, work, True, .00032).tobytes()
        cap = np.full(h, len(table) - 1, np.int64)
        data, _ = _clouds(q, mask, cap, work, True)
        header = struct.pack("<4Ihd", h, w, len(zeros), limit, emin - bits, self.relative)
        return np.frombuffer(header + zeros + data.tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast("B")
        h, w, n, limit, shift, relative = struct.unpack_from("<4Ihd", src)
        if not (2 <= h <= 1024 and w and 4 <= n <= len(src) - 30 and relative == self.relative):
            raise ValueError("Invalid packet or configuration")
        _, table = _intervals(limit, relative)
        mask = np.zeros((h, w), np.uint8)
        _bitmap(mask, h, np.frombuffer(src[26:26 + n], np.uint8).copy(), False, .00032)
        payload = np.frombuffer(src[26+n:], np.uint8).copy()
        cap = np.full(h, len(table) - 1, np.int64)
        _, q = _clouds(np.zeros((h, w), np.int32), mask.astype(bool), cap, payload, False)
        result = np.ldexp(table[q.astype(np.int32)], shift)
        if out is not None:
            np.copyto(out, result)
            return out
        return result
