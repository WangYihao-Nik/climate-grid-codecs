"""Bounded palettes for gridded cloud fractions. Yihao WANG."""
import numpy as np
import math
import struct
from numcodecs.abc import Codec
from numba import njit
from maskedmoisture import _bit, _init, _flush, _bitmap


@njit(cache=True)
def _clouds(x, mask, maximum, stream, enc):
    decay = .999
    clip = 1.6
    lr = .00022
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
            # The cloud boundary breaks the neighbourhood used for extrapolation.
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
                raw = x[row - 4, i - 5]
                maximum0 = maximum[row - 4]
                pred = max(1., min(maximum0, pred))
                bp = round(pred)
                er0 = int(raw - bp) if enc else 0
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
                # Near the limits, code endpoint hits explicitly before the residual.
                extreme = 0
                if bp <= 3 or bp >= maximum0 - 3:
                    extreme = 1 if bp <= 3 else maximum0
                    M[5] = 731
                if extreme and _bit(stream, enc, t0, int(raw == extreme), 36, 6, 9011 + int(bp <= 3), lr):
                    q = extreme - bp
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
                    allowed = bp - q > int(extreme == 1) and bp + q <= maximum0 - int(extreme > 1)
                    if bp + q > maximum0 - int(extreme > 1):
                        q = -q
                    if q and allowed:
                        M[5] = 680 + min(k0, 8)
                        if _bit(stream, enc, t0, int(er0 < 0), 36, 6, 11000 + min(k0, 5), lr):
                            q = -q
                val = bp + q
                z[row, i] = val
            else:
                z[row, i] = 0.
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
    return (_flush(t0, stream) if enc else stream), z[4:, 5:w + 5]


def _palette(bits):
    # Merge adjacent quantization levels only while their one-percent
    # intervals intersect. The decoder reconstructs the same palette.
    m = 1 << bits
    vals = []
    idx = []
    n = 0
    while n <= m:
        j = min(m, math.floor(n * 1.009999999 / .990000001))
        mid = .5 * (1.01 * n + .99 * j)
        vals.append(mid / m)
        idx.extend([len(vals) - 1] * (j - n + 1))
        n = j + 1
    return np.array(vals), np.array(idx)


class CloudFraction(Codec):
    """Approximate packed binary fractions with a pointwise 1% relative bound."""
    codec_id = "yihao.cloud_fraction.v1"

    def encode(self, buf):
        a = np.asarray(buf)
        if a.ndim != 3 or not a.size or a.dtype != np.float64 or not 2 <= a.shape[1] <= 1024:
            raise ValueError("expected a nonempty (level, latitude, longitude) float64 grid")
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError("expected finite cloud fractions in the unit interval")
        t, h, w = a.shape
        q = np.empty(a.shape, np.int32)
        bp = []
        caps = []
        for i, layer in enumerate(a):
            # The source report can use a different binary precision for each level.
            bits = next((k for k in range(19) if np.all(layer * (1 << k) == np.rint(layer * (1 << k)))), None)
            if bits is None:
                raise ValueError("expected an input on a binary lattice of up to 18 fractional bits")
            vals, idx = _palette(bits)
            q[i] = idx[np.rint(layer * (1 << bits)).astype(int)]
            caps.append(len(vals) - 1)
            bp.append(bits)
        q = q.reshape(-1, w)
        mask = q > 0
        work = np.empty(a.size * 6 + 64, np.uint8)
        bits = _bitmap(mask.astype(np.uint8), h, work, True, .00032).tobytes()
        data, _ = _clouds(q, mask, np.repeat(np.asarray(caps, np.int64), h), work, True)
        head = struct.pack("<4I", t, h, w, len(bits)) + bytes(bp)
        return np.frombuffer(head + bits + data.tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast("B")
        t, h, w, k = struct.unpack_from("<4I", src)
        if not (t and w and 2 <= h <= 1024) or k < 4 or k + t + 20 > len(src):
            raise ValueError("invalid packet")
        bp = src[16:16 + t]
        if max(bp) > 18:
            raise ValueError("unsupported precision")
        tables = [_palette(p)[0] for p in bp]
        caps = np.repeat(np.array([len(a) - 1 for a in tables], np.int64), h)
        b = 16 + t
        m = np.zeros((t * h, w), np.uint8)
        _bitmap(m, h, np.frombuffer(src[b:b + k], np.uint8).copy(), False, .00032)
        _, q = _clouds(np.zeros((t * h, w), np.int32), m.astype(bool), caps,
                       np.frombuffer(src[b + k:], np.uint8).copy(), False)
        index = q.astype(np.int32).reshape(t, h, w)
        y = np.stack([vals[indices]for vals, indices in zip(tables, index)])
        if out is not None:
            np.copyto(out, y)
            return out
        return y
