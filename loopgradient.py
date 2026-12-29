"""Closed-loop gradient coding for the Climet spatial-gradient challenge.
Author: Yihao WANG. No external model, training data, or precomputed field.
"""
import numpy as np
import math
import struct
import zlib
from numba import njit
from numcodecs.abc import Codec


@njit(cache=True)
def _decision(stream, enc, ar, ct, ix, y):
    lo, hi, x, pos = ar
    a = 1 + 2 * ct[ix, 0]
    b = 1 + 2 * ct[ix, 1]
    mid = lo + ((hi - lo) * b) // (a + b)
    if not enc:
        y = int(x <= mid)
    if y:
        hi = mid
    else:
        lo = mid + 1
    while (lo ^ hi) < 16777216:
        if pos >= len(stream):
            raise ValueError('short stream')
        if enc:
            stream[pos] = hi >> 24
        else:
            x = ((x << 8) | int(stream[pos])) & 4294967295
        pos += 1
        lo = (lo << 8) & 4294967295
        hi = ((hi << 8) | 255) & 4294967295
    ar[0] = lo
    ar[1] = hi
    ar[2] = x
    ar[3] = pos
    ct[ix, y] += 1
    if a + b >= 12000:
        ct[ix, 0] >>= 1
        ct[ix, 1] >>= 1
    return y


@njit(cache=True)
def _symbol(stream, enc, ar, ct, ctx, y, frac):
    # Exponential-Golomb magnitude followed by a signed residual.
    base = ctx * 1024
    v = abs(y) + 1
    k = 0
    while k < 24 and _decision(stream, enc, ar, ct, base + k, int(v >= (2 << k))):
        k += 1
    m = 1
    for j in range(k):
        off = base + 32 + k * 32 + m if j < 4 else 32768
        m = 2 * m + _decision(stream, enc, ar, ct, off, (v >> (k - 1 - j)) & 1)
    if m == 1:
        return 0
    neg = _decision(stream, enc, ar, ct, base + 900 + min(4, k) *
                    4 + min(3, max(0, int(4 * frac + 2))), int(y < 0))
    return (m - 1) * (1 - 2 * neg)


def _quantize(a, stride, delta):
    d = (np.roll(a, -stride, axis=-1) - a) / delta
    m = d.shape[-1] // stride
    flat = d.reshape(-1, m, stride).transpose(0, 2, 1).reshape(-1, m)
    # Pick a phase k/m so that sum(round(d+k/m)) is k. Subtracting
    # the coded lane mean later restores exact telescoping closure. The
    # crossing histogram tests all m phases in O(m) work per lane.
    q = np.floor(flat + .5).astype(np.int32)
    tap = np.ceil((q + .5 - flat) * m).astype(np.int32)
    events = np.zeros((len(flat), m + 1), np.int32)
    np.add.at(events, (np.arange(len(flat))[:, None], tap), 1)
    f = q.sum(1)[:, None] + events.cumsum(1)[:, :m] - np.arange(m)
    if not np.all(np.any(f == 0, 1)):
        raise ValueError('loop')
    order = np.arange(m)
    order = np.argsort(np.minimum(order, m - order), kind='stable')
    r = order[np.argmax(f[:, order] == 0, 1)]
    r = np.where(r > m // 2, r - m, r)
    q = np.floor(flat + .5 + r[:, None] / m).astype(np.int32)
    if not np.all(q.sum(1) == r):
        raise ValueError('inconsistent closure')
    return q.reshape(-1, stride, m).transpose(0, 2, 1).reshape(a.shape)


@njit(cache=True)
def _grid(x, stream, enc):
    decay = .999
    clip = 2.
    ar = np.array([0, 4294967295, 0, 0], np.int64)
    if not enc:
        if len(stream) < 4:
            raise ValueError('truncated')
        for b in stream[:4]:
            ar[2] = 256 * ar[2] + b
        ar[3] = 4
    ct = np.zeros((32770, 2), np.int32)
    h, w = x.shape
    z = np.zeros((h + 4, w + 10), np.float64)
    z[4:, 5:w + 5] = x
    e = np.zeros_like(z)
    a = np.zeros_like(z)
    u = np.zeros(18)
    r = np.zeros(18)
    weights = np.zeros((1, 18))
    P = np.zeros((1, 18, 18))
    g = 0
    for row in range(4, h + 4):
        for i in range(5, w + 5):
            l = z[row, i - 1]
            n = z[row - 1, i]
            d = z[row - 1, i - 1]
            t = z[row - 1, i + 1]
            ll = z[row, i - 2]
            nn = z[row - 2, i]
            dd = z[row - 2, i - 2]
            nt = z[row - 2, i + 1]
            a1 = abs(l - d) + abs(t - n) + abs(l - ll) + abs(n - z[row - 1, i - 2])
            a2 = abs(l - d) + abs(n - nn) + abs(n - d) + abs(t - nt)
            a3 = (abs(e[row, i - 1]) * 3 + abs(e[row - 1, i]) * 3 + abs(e[row - 1, i - 1]) +
                  abs(e[row - 1, i + 1]) * 2 + abs(e[row - 2, i]) + abs(e[row, i - 2])) / 11
            a[row, i] = .45 * a3 + .55 * (a1 + a2) / 10
            # Recondition the inverse covariance periodically, keeping the predictor.
            if ((row - 4) * w + i - 5) % 8192 == 0:
                P.fill(0.)
                for j in range(18):
                    P[g, j, j] = .1
            # The 18 regressors use the already restored part of the raster.
            u[0] = 1
            u[1] = n - l
            u[2] = n - d
            u[3] = t - n
            u[4] = l - ll
            u[5] = n - nn
            u[6] = t - nt
            u[7] = d - z[row - 1, i - 2]
            u[8] = d - dd
            u[9] = nn - z[row - 2, i - 1]
            u[10] = z[row - 1, i + 2] - t
            u[11] = ll - z[row, i - 3]
            u[12] = nn - z[row - 3, i]
            u[13] = d - z[row - 3, i - 1]
            u[14] = t - z[row - 3, i + 1]
            u[15] = ll - z[row, i - 4]
            u[16] = z[row - 2, i + 2] - nt
            u[17] = d - z[row - 1, i - 3]
            scale = 1 / (.5 + a[row, i])
            pred = l
            for j in range(18):
                pred += u[j] * weights[g, j]
                u[j] *= scale
            if clip:
                pred = min(max(pred, min(l, n, d, t) - clip * (a3 + .5)), max(l, n, d, t) + clip * (a3 + .5))
            pred0 = int(np.rint(pred))
            ctx = min(31, int(math.log2(1 + a[row, i]) * 2))
            res = _symbol(stream, enc, ar, ct, ctx, int(z[row, i]) - pred0, pred - pred0)
            z[row, i] = pred0 + res
            err = z[row, i] - pred
            e[row, i] = err
            # Online normalized recursive least squares, no fitted coefficients.
            denom = decay
            for j in range(18):
                b = 0.
                for v in range(18):
                    b += P[g, j, v] * u[v]
                r[j] = b
                denom += u[j] * b
            for j in range(18):
                weights[g, j] += err * scale * r[j] / denom
                for v in range(j + 1):
                    P[g, v, j] = P[g, j, v] = (P[g, j, v] - r[j] * r[v] / denom) / decay
    if enc:
        p = ar[3]
        for j in range(4):
            stream[p + j] = (ar[0] >> (24 - 8 * j)) & 255
        return p + 4
    x[:, :] = z[4:, 5:w + 5]
    return ar[3]


def _centered(q, stride, delta):
    """Integrate each longitude cycle and remove its arbitrary constant."""
    a = q.reshape(*q.shape[:2], -1, stride).astype(np.float64)
    a -= a.mean(axis=2, keepdims=True)
    y = np.zeros_like(a)
    y[:, :, 1:, :] = np.cumsum(a[:, :, :-1, :], axis=2)
    y -= y.mean(axis=2, keepdims=True)
    return y * delta


class LoopGradient(Codec):
    """Bound the stride-ten longitudinal gradient on a uniform 0.25 degree grid."""

    codec_id = "yihao.loop_gradient.v1"

    def __init__(self, stride=10, spacing=0.25, tolerance=1e-6):
        self.stride = int(stride)
        self.spacing = float(spacing)
        self.tolerance = float(tolerance)
        if self.stride < 1 or self.spacing <= 0 or self.tolerance <= 0:
            raise ValueError("invalid grid specification")

    def _step(self):
        return 2 * self.stride * self.spacing * self.tolerance * (1 - 2e-7)

    def encode(self, buf):
        a = np.asarray(buf)
        if a.ndim != 3 or a.dtype != np.dtype("float64") or a.shape[-1] % self.stride or not a.size:
            raise ValueError(
                "expected a nonempty (time, latitude, longitude) float64 grid with complete cycles")
        if not np.isfinite(a).all() or np.max(np.abs(a)) > self._step() * 100000:
            raise ValueError("outside the supported range of humidity fields")
        delta = self._step()
        q = np.ascontiguousarray(_quantize(a, self.stride, delta))
        raw = np.empty(a.size * 8 + 32, np.uint8)
        size = _grid(q.reshape(-1, a.shape[-1]), raw, True)

        # Each cycle has one degree of freedom after its differences are known.
        # Retain actual per-cycle means and protect nonnegative humidity values.
        y = _centered(q, self.stride, delta)
        means = a.reshape(y.shape).mean(axis=2)
        anchors = np.rint(means / delta * 32)
        if a.min() >= 0:
            anchors = np.maximum(anchors, np.ceil(-y.min(axis=2) / delta * 32))
        anchors = anchors.astype(np.int32)
        inc = np.diff(anchors, axis=2, prepend=np.zeros_like(anchors[:, :, :1]))
        packed = zlib.compress(inc.astype('<i4').tobytes(), 9)
        head = struct.pack('<4I', *a.shape, len(packed))
        return np.frombuffer(head + packed + raw[:size].tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast('B')
        t, h, w, n = struct.unpack_from('<4I', src)
        if not (t and h and w) or w % self.stride or n > len(src) - 20:
            raise ValueError("invalid frame")
        inc = np.frombuffer(zlib.decompress(src[16:16 + n]), '<i4')
        if inc.size != t * h * self.stride:
            raise ValueError("incorrect number of anchors")
        anchors = inc.reshape(t, h, self.stride).cumsum(axis=2)
        q = np.zeros((t, h, w), np.int32)
        payload = np.frombuffer(src[16 + n:], np.uint8).copy()
        if _grid(q.reshape(-1, w), payload, False) != len(payload):
            raise ValueError("bad payload size")
        delta = self._step()
        y = _centered(q, self.stride, delta)
        y += anchors[:, :, None, :] * (delta / 32)
        y = y.reshape(t, h, w)
        if out is not None:
            np.copyto(out, y)
            return out
        return y
