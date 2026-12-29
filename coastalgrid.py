"""Coastline-aware coding of ERA5 wind and wave fields. Yihao WANG."""
import numpy as np
import math
import struct
from numcodecs.abc import Codec
from numba import njit
from maskedmoisture import _bit, _init, _flush, _bitmap


@njit(cache=True)
def _sea(x, mask, step, stream, enc, dead):
    decay = .999
    clip = 1.8
    lr = .00027
    valid = np.zeros((x.shape[0] + 4, x.shape[1] + 10), np.int8)
    valid[4:, 5:-5] = mask
    t0 = _init(stream, enc)
    C = t0[4]
    M = t0[7]
    h, w = x.shape
    z = np.zeros((h + 4, w + 10), np.float64)

    e = np.zeros_like(z)
    a = np.zeros_like(z)
    u = np.zeros(18)
    r = np.zeros(18)
    weights = np.zeros((1, 18))
    P = np.zeros((1, 18, 18))
    for g in range(1):
        for j in range(18):
            P[g, j, j] = .1
    for row in range(4, h + 4):
        for i in range(5, w + 5):
            if ((row - 4) * w + i - 5) % 8192 == 0:
                P.fill(0.)
                for g in range(1):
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
            # Scale gradients so rapid wave changes have bounded influence.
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
            ml = valid[row, i - 1]
            mn = valid[row - 1, i]
            md = valid[row - 1, i - 1]
            mt = valid[row - 1, i + 1]
            # Switch to reduced stencils where a coastline interrupts the raster.
            if not (ml and mn):
                if ml:
                    pred = l
                elif mn:
                    pred = n
                elif mt:
                    pred = t
                elif md:
                    pred = d
                else:
                    pred = .5 * (l + n)
            elif not (md and mt):
                pred = .62 * l + .38 * n
            pred = min(100000., max(-100000., pred))
            if mask[row - 4, i - 5]:
                raw = x[row - 4, i - 5] / step
                bp = pred
                er0 = (0 if abs(raw - bp) <= dead else (math.floor(abs(raw - bp) - dead) + 1)
                       * (1 if raw > bp else -1)) if enc else 0
                if abs(er0) > 131071:
                    raise ValueError('residual out of range')
                act = int(math.log2(1 + a[row, i]) * 4)
                ev = int(math.log2(1 + a3) * 4)
                slope = int(math.log2(1 + (a1 + a2) * .1) * 4)
                al = int(math.log2(1 + a1) * 2)
                an = int(math.log2(1 + a2) * 2)
                p0 = int(math.log2(1 + abs(bp)) * 3)
                val0 = round(bp / 16)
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
                C[28] = int(ml + 2 * mn + 4 * md + 8 * mt)
                C[29] = int(ml + 2 * mn + 4 * md + 8 * mt + 16 * valid[row - 2, i] + 32 * valid[row, i - 2])
                C[30] = int((l - d) * (n - d) > 0) + 2 * int(l > n) + 4 * \
                    int(t > n) + 8 * int(fl > 0) + 16 * int(fn > 0)
                C[31] = act * 41 + p0
                C[32] = round(.25 * (2 * l + n + d))
                C[33] = abs(fl) + abs(fn)
                C[34] = round(l + n - 2 * bp)
                C[35] = act * 41 + round(l + n - t - d)
                M[0] = min(act, 63)
                M[1] = 64 + min(63, p0)
                M[2] = 128 + pattern
                M[3] = 256 + min(127, abs(val0))
                M[4] = 384 + min(191, (row - 4) // 4)
                # Predict residual magnitude before coding the sign.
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
                if q:
                    M[5] = 680 + min(k0, 8)
                    if _bit(stream, enc, t0, int(er0 < 0), 36, 6, 11000 + min(k0, 5), lr):
                        q = -q
                val = bp + (q + (dead - .5) * (1 if q > 0 else -1) if q else 0.)
                z[row, i] = val
            else:
                z[row, i] = (l if ml else n if mn else t if mt else (l + n) * .5)
                continue
            err = z[row, i] - pred
            e[row, i] = err
            if not (ml and mn and md):
                continue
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
    return (_flush(t0, stream) if enc else stream), z[4:, 5:w + 5] * step


class CoastalGrid(Codec):
    """Predict nonnegative two-dimensional marine data with a missing-value map."""
    codec_id = "yihao.coastal_grid.v1"

    def __init__(self, step, deadzone=.65):
        self.step = float(step)
        self.deadzone = float(deadzone)
        if not np.isfinite(step) or not 0 < self.step <= 10 or not .5 <= self.deadzone <= .99:
            raise ValueError("invalid quantizer")

    def encode(self, buf):
        x = np.asarray(buf)
        if x.dtype != np.float64 or x.ndim != 2 or not x.size or not 2 <= x.shape[0] <= 1024:
            raise ValueError("expected a 2D float64 field")
        if np.any((x < 0) | (x > 360.0000001)):
            raise ValueError("expected nonnegative wave or direction data")
        mask = ~np.isnan(x)
        work = np.empty(x.size * 12 + 64, np.uint8)
        bits = _bitmap(mask.astype(np.uint8), x.shape[0], work, True, .00032).tobytes()
        payload, _ = _sea(x, mask, self.step, work, True, self.deadzone)
        header = struct.pack('<3I2d', *x.shape, len(bits), self.step, self.deadzone)
        return np.frombuffer(header + bits + payload.tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast('B')
        h, w, k, step, deadzone = struct.unpack_from('<3I2d', src)
        if not 2 <= h <= 1024 or not w or k < 4 or k > len(
                src) - 32 or step != self.step or deadzone != self.deadzone:
            raise ValueError('invalid packet or configuration')
        bits = np.zeros((h, w), np.uint8)
        _bitmap(bits, h, np.frombuffer(src[28:28 + k], np.uint8).copy(), False, .00032)
        mask = bits.astype(bool)
        _, y = _sea(np.zeros((h, w)), mask, step, np.frombuffer(
            src[28 + k:], np.uint8).copy(), False, deadzone)
        y = np.clip(y, 0., 360.)
        y[~mask] = np.nan
        if out is not None:
            np.copyto(out, y)
            return out
        return y
