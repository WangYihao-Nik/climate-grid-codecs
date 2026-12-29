"""Predict two cumulative rainfall grids in log space. Yihao WANG."""
import numpy as np
import math
import struct
from numcodecs.abc import Codec
from numba import njit
from maskedmoisture import _bit, _init, _flush, _bitmap


@njit(cache=True)
def _delta(x, mask, first, mask0, initial, stream, enc):
    ns = 1
    decay = .999
    clip = 1.8
    lr = .00013 if initial else .00022
    t0 = _init(stream, enc)
    C = t0[4]
    M = t0[7]
    h, w = x.shape
    z = np.zeros((h + 4, w + 10), np.float64)

    e = np.zeros_like(z)
    a = np.zeros_like(z)
    u = np.zeros(18)
    r = np.zeros(18)
    weights = np.zeros((2 * ns, 18))
    P = np.zeros((2 * ns, 18, 18))
    for g in range(2 * ns):
        for j in range(18):
            P[g, j, j] = .1
    for row in range(4, h + 4):
        for i in range(5, w + 5):
            if ((row - 4) * w + i - 5) % 8192 == 0:
                P.fill(0.)
                for g in range(2 * ns):
                    for j in range(18):
                        P[g, j, j] = .1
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
            g = 0
            # Predict from the 18 already decoded gradients in the local neighbourhood.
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
            if initial:
                if i < 6 or l == 0:
                    if n == 0:
                        pred = -220
                    else:
                        pred = n
                elif n == 0:
                    pred = l
            else:
                pred = max(0., pred)
            pred = min(2400., max(-2400., pred))
            if mask[row - 4, i - 5]:
                raw = x[row - 4, i - 5]
                bp = pred if initial else round(pred)
                er0 = round(raw - bp) if enc else 0
                if enc and (abs(er0) > 131071 or (not initial and mask0[row - 4, i - 5] and er0 + bp < 0)):
                    raise ValueError('unsupported cumulative residual')
                B = first[row - 4, i - 5]
                act = int(math.log2(1 + a[row, i]) * 4)
                ev = int(math.log2(1 + a3) * 4)
                slope = int(math.log2(1 + (a1 + a2) * .1) * 4)
                al = int(math.log2(1 + a1) * 2)
                an = int(math.log2(1 + a2) * 2)
                p0 = int(math.log2(1 + abs(bp)) * 3)
                val0 = round((bp if initial else B) / 16)
                lq = round(l - bp)
                nq = round(n - bp)
                dq = round(d - bp)
                tq = round(t - bp)
                fl = round(e[row, i - 1])
                fn = round(e[row - 1, i])
                fd = round(e[row - 1, i - 1])
                ft = round(e[row - 1, i + 1])
                tex = min(63, abs(fl) + abs(fn) + abs(ft) + abs(fd))
                pattern = int(lq == 0) + 2 * int(nq == 0) + 4 * int(fl == 0) + 8 * \
                    int(fn == 0) + 16 * int(fd == 0) + 32 * int(ft == 0)
                C[0] = 0
                C[1] = act
                C[2] = ev
                C[3] = slope
                C[4] = al
                C[5] = an
                C[6] = al + an * 96
                C[7] = p0
                C[8] = val0
                C[9] = lq
                C[10] = nq
                C[11] = dq
                C[12] = tq
                C[13] = fl
                C[14] = fn
                C[15] = fd
                C[16] = ft
                C[17] = tex
                C[18] = pattern
                C[19] = lq * 91 + nq
                C[20] = fl * 91 + fn
                C[21] = ev * 111 + slope
                C[22] = act * 91 + val0
                C[23] = pattern * 91 + act
                C[24] = tex * 133 + act
                C[25] = row
                C[26] = (row - 4) // 8
                C[27] = round(bp)
                C[28] = int(mask0[row - 4, i - 5])
                C[29] = int(l > 0) + 2 * int(n > 0) + 4 * int(d > 0) + 8 * \
                    int(t > 0) + 16 * int(ll > 0) + 32 * int(nn > 0)
                C[30] = int((l - d) * (n - d) > 0) + 2 * int(l > n) + 4 * \
                    int(t > n) + 8 * int(fl > 0) + 16 * int(fn > 0)
                C[31] = act * 41 + p0
                C[32] = round(.25 * (2 * l + n + d))
                C[33] = abs(fl) + abs(fn)
                C[34] = round((pred - bp) * 8)
                C[35] = act * 41 + round((pred - bp) * 8)
                M[0] = min(act, 63)
                M[1] = 64 + min(63, p0)
                M[2] = 128 + pattern
                M[3] = 256 + min(127, abs(val0))
                M[4] = 384 + min(191, (row - 4) // 4)
                # Accumulated precipitation cannot decrease. Signal a likely unchanged cell
                # explicitly and omit impossible negative corrections at the lower bound.
                usezero = (not initial and mask0[row - 4, i - 5] and bp < 3)
                M[5] = 713
                if usezero and _bit(stream, enc, t0, int(bp + er0 == 0), 36, 6, 9999, lr):
                    val = 0.
                else:
                    v = abs(er0) + 1
                    k0 = 0
                    while k0 < 18:
                        M[5] = 600 + k0
                        if not _bit(stream, enc, t0, int(v >= (2 << k0)), 36, 6, k0, lr):
                            break
                        k0 += 1
                    q = 1
                    for j0 in range(k0):
                        M[5] = 630 + j0
                        q = 2 * q + _bit(stream, enc, t0, (v >> (k0 - j0 - 1)) & 1,
                                         36 if j0 < 3 else 3, 6, 32 * k0 + q + 50, lr)
                    q -= 1
                    allowed = initial or not mask0[row - 4, i - 5] or q <= (round(bp) - int(usezero))
                    if q and allowed:
                        M[5] = 680 + min(k0, 8)
                        if _bit(stream, enc, t0, int(er0 < 0), 36, 6, 11000 + min(k0, 5), lr):
                            q = -q
                    val = bp + q
                z[row, i] = val
            else:
                z[row, i] = pred if initial else 0.
            err = z[row, i] - pred
            e[row, i] = err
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
    return (_flush(t0, stream) if enc else stream), z[4:, 5:w + 5]


class CumulativeRain(Codec):
    """A paired float64 field with a 1% relative-error bound and exact zeros."""
    codec_id = "yihao.cumulative_rain.v1"
    _eps = .0099999999

    def _step(self):
        return np.log((1 + self._eps) / (1 - self._eps))

    def encode(self, buf):
        a = np.asarray(buf)
        if a.ndim != 3 or a.shape[0] != 2 or a.dtype != np.float64 or not 2 <= a.shape[1] <= 1024 or not a.size:
            raise ValueError("expected a pair of two-dimensional float64 fields")
        if not np.isfinite(a).all() or np.any(a < 0) or np.any(a[1] < a[0]):
            raise ValueError("expected nonnegative, nondecreasing precipitation")
        _, h, w = a.shape
        mask = a > 0
        logs = np.log(np.where(mask, a, 1.)) / self._step()
        work = np.empty(a.size * 10 + 64, np.uint8)
        bits = _bitmap(mask.reshape(-1, w).astype(np.uint8), h, work, True, .00032).tobytes()
        initial, base = _delta(logs[0], mask[0], np.zeros_like(logs[0]), mask[0], True, work, True)
        first = initial.tobytes()
        change, _ = _delta(logs[1] - base, mask[1], np.ascontiguousarray(base), mask[0], False, work, True)
        head = struct.pack('<4I', h, w, len(bits), len(first))
        return np.frombuffer(head + bits + first + change.tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast('B')
        h, w, s, r = struct.unpack_from('<4I', src)
        if not w or not 2 <= h <= 1024 or min(s, r) < 4 or s + r + 20 > len(src):
            raise ValueError("invalid packet")
        raw = np.frombuffer(src[16:], np.uint8).copy()
        bits = np.zeros((2 * h, w), np.uint8)
        _bitmap(bits, h, raw[:s], False, .00032)
        mask = bits.reshape(2, h, w).astype(bool)
        empty = np.zeros((h, w), np.float64)
        _, base = _delta(empty, mask[0], empty, mask[0], True, raw[s:s + r], False)
        _, change = _delta(empty, mask[1], np.ascontiguousarray(base), mask[0], False, raw[s + r:], False)
        logs = np.stack((base, base + change))
        y = np.zeros_like(logs)
        # Center each logarithmic interval so the decoded ratio ranges
        # from 1-epsilon to 1+epsilon, including both endpoints.
        y[mask] = np.sqrt(1 - self._eps**2) * np.exp(logs[mask] * self._step())
        if out is not None:
            np.copyto(out, y)
            return out
        return y
