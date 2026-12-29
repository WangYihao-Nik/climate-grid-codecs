"""Lossless coding for small-alphabet classification rasters. Yihao WANG."""
import struct
import numpy as np
from numcodecs.abc import Codec
from numba import njit
from maskedmoisture import _init, _bit, _flush


@njit(cache=True)
def _raster(a, stream, enc, rate, alpha):
    st = _init(stream, enc)
    C = st[4]
    M = st[7]
    H, W = a.shape
    z = np.zeros((H + 5, W + 12), np.int32)
    loc = np.zeros((H + 5, W + 12), np.int32)
    up = np.zeros(W, np.int32)
    candidates = np.zeros(32, np.int32)
    for r in range(H):
        j = r + 5
        run = 0
        hist = 0
        for c in range(W):
            i = c + 6
            l = z[j, i - 1]
            n = z[j - 1, i]
            d = z[j - 1, i - 1]
            t = z[j - 1, i + 1]
            ll = z[j, i - 2]
            nn = z[j - 2, i]
            dd = z[j - 2, i - 2]
            nt = z[j - 2, i + 1]
            x = z[j - 1, i - 2]
            y = z[j - 1, i + 2]
            v = z[j - 2, i - 1]
            p = l + (n << 5)
            b = d + (t << 5)
            # Equality patterns are invariant to the numbers used for each class.
            pat = int(l == n) + 2 * int(l == d) + 4 * int(l == t) + 8 * \
                int(n == d) + 16 * int(n == t) + 32 * int(d == t)
            bits = pat + 64 * int(ll == l) + 128 * int(nn == n) + 256 * int(x == d) + 512 * int(t == y)
            border = int(l == n) + 2 * int(n == d) + 4 * int(n == t) + 8 * \
                int(t == nt) + 16 * int(nn == n) + 32 * int(n == v)
            sem = 0
            delta = 0
            for k in range(-4, 5):
                sem = (sem << 1) + int(z[j - 1, i + k] == l)
                delta = (delta << 1) + int(z[j - 1, i + k] == z[j - 2, i + k])
            C[0] = 0
            C[1] = pat
            C[2] = bits
            C[3] = border
            C[4] = l
            C[5] = n
            C[6] = p
            C[7] = p + 1024 * b
            C[8] = sem
            C[9] = delta
            C[10] = (sem << 9) + delta
            C[11] = min(200, run)
            C[12] = min(200, up[c])
            C[13] = min(32, run) * 1024 + bits
            C[14] = min(32, up[c]) * 1024 + bits
            C[15] = bits + (l << 10)
            C[16] = bits + (n << 10)
            C[17] = top = bits + (p << 10)
            C[18] = hist & 63
            C[19] = (hist & 255) * 1024 + bits
            C[20] = sem + (l << 10)
            C[21] = delta + (p << 10)
            C[22] = top + ((ll + 32 * nn) << 20)
            C[23] = pat * 8192 + c
            C[24] = pat * 4096 + r
            C[25] = l * 2048 + (r >> 2)
            C[26] = (p + 1024 * b) * 1024 + x + 32 * y
            C[27] = int(d == v) + 2 * int(n == nn) + 4 * int(t == nt) + \
                8 * int(v == nn) + 16 * int(nn == nt) + 32 * pat
            C[28] = loc[j - 1, i] + 64 * loc[j - 1, i - 1] + 4096 * loc[j - 1, i + 1] + 262144 * pat
            C[29] = min(19, up[c]) * 32 + min(19, run)
            C[30] = pat * 16384 + min(127, up[c]) * 128 + min(127, run)
            C[31] = min(15, run) * 4096 + sem + 512 * int(l == n)
            C[32] = min(15, run) * 4096 + delta + 512 * int(l == n)
            C[33] = int(ll == l) + 2 * int(x == d) + 4 * int(ll == x) + 8 * \
                int(t == y) + 16 * int(v == d) + 32 * int(nt == t) + 64 * border
            M[0] = pat
            M[1] = 64 + l
            M[2] = 128 + border
            M[3] = 192 + min(31, run) + 32 * int(l == n)
            M[4] = 256 + min(31, up[c]) + 32 * int(l == n)
            M[5] = 320 + p
            src = int(a[r, c]) if enc else 0
            # First try the immediately preceding class. At boundaries, enumerate
            # distinct local labels before falling back to global frequency order.
            if _bit(stream, enc, st, int(src != l), 34, 6, 0, rate):
                cnt = 0
                used = 1 << l
                for h in (n, t, d, ll, x, y, nn, nt, v, dd):
                    if not used & (1 << h):
                        candidates[cnt] = h
                        cnt += 1
                        used |= 1 << h
                for h in range(alpha):
                    if not used & (1 << h):
                        candidates[cnt] = h
                        cnt += 1
                k = 0
                while k + 1 < cnt:
                    M[6] = 1344 + k
                    if not _bit(stream, enc, st, int(src != candidates[k]), 34, 7, k + 1, rate):
                        break
                    k += 1
                value = candidates[k]
            else:
                value = l
            z[j, i] = value
            loc[j, i] = int(value != l) + 2 * int(value != n) + 4 * int(value != d)
            if not enc:
                a[r, c] = value
            up[c] = up[c] + 1 if value == n else 0
            run = run + 1 if value == l else 0
            hist = ((hist << 1) + int(value != l)) & 8191
    return _flush(st, stream) if enc else stream


class ClassRaster(Codec):
    """Reproduce every finite integer label, including the original float64 representation."""
    codec_id = "yihao.class_raster.v1"

    def encode(self, buf):
        x = np.asarray(buf)
        if x.dtype != np.float64 or x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("expected a finite, two-dimensional float64 raster")
        labels, counts = np.unique(x, return_counts=True)
        if (len(labels) > 32 or np.any(labels < 0) or np.any(labels > 255) or
                np.any(labels != np.rint(labels)) or np.any((x == 0) & np.signbit(x))):
            raise ValueError("expected at most 32 nonnegative one-byte labels")
        palette = labels[np.argsort(-counts, kind="stable")].astype(np.uint8)
        index = np.empty(x.shape, np.uint8)
        for j, y in enumerate(palette):
            index[x == y] = j
        work = np.empty(x.size * 8 + 64, np.uint8)
        packet = _raster(index, work, True, .00013, len(palette))
        head = struct.pack("<2IB", *x.shape, len(palette)) + palette.tobytes()
        return np.frombuffer(head + packet.tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast("B")
        h, w, k = struct.unpack_from("<2IB", src)
        if not (h and w and 1 <= k <= 32) or len(src) < 13 + k:
            raise ValueError("invalid raster")
        palette = np.frombuffer(src[9:9 + k], np.uint8)
        rank = np.zeros((h, w), np.uint8)
        _raster(rank, np.frombuffer(src[9 + k:], np.uint8).copy(), False, .00013, k)
        y = palette[rank].astype(np.float64)
        if out is not None:
            np.copyto(out, y)
            return out
        return y
