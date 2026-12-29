"""Adaptive raster codec for gridded meteorological fields. Yihao WANG."""
import math
import numpy as np
import struct
from numcodecs.abc import Codec
from numba import njit


@njit(cache=True)
def _init(stream, enc):
    interval = np.array([0, 4294967295, 0, 0], np.int64)
    if not enc:
        if len(stream) < 4:
            raise ValueError("truncated packet")
        for b in stream[:4]:
            interval[2] = 256 * interval[2] + b
        interval[3] = 4
    counter = np.zeros(1 << 23, np.uint32)
    weights = np.zeros((2048, 96), np.float64)
    ll = np.empty(4096)
    for j in range(len(ll)):
        ll[j] = math.log(j + .12)
    return interval, counter, weights, ll, np.empty(48, np.int64), np.empty(
        48, np.int64), np.empty(96), np.empty(12, np.int64), np.empty(48, np.int64)


@njit(cache=True)
def _bit(stream, enc, t, y, d, a, h, lr):
    ar, co, W, ll, C, idx, V, M, state = t
    # Blend the active context probabilities in log-odds space.
    p = 0
    seen = 0
    distinct = 0
    for j in range(d):
        u = (C[j] + j * 148369 + h * 8863419) & 4294967295
        v = ((u ^ (u >> 16)) * 1310987057) & 4294967295
        v = ((v ^ (v >> 13)) * 99998317) & 4294967295
        ix = v >> 9
        tag = (v & 255) << 24
        st = co[ix]
        if (st & 4278190080) != tag:
            st = tag
        idx[j] = ix
        state[j] = st
        x0 = st & 4095
        x1 = (st >> 12) & 4095
        b = ll[x1] - ll[x0]
        V[p] = b
        V[p + 1] = 0. if x0 * x1 else b
        p += 2
        if x0 + x1:
            seen += 1
        if x0 * x1:
            distinct += 1
    V[p] = 1
    p += 1
    M[a] = 1536 + (seen >> 1) + (distinct >> 1) * 20
    M[a + 1] = 2047
    score = 0.
    for j in range(a + 2):
        q = M[j]
        for k in range(p):
            score += W[q, k] * V[k]
    prob = max(1, min(65535, int(.5 + 65536 / (1 + math.exp(-max(-15., min(15., score)))))))
    lo, hi, x, pos = ar
    mid = lo + (((hi - lo) * prob) >> 16)
    if not enc:
        y = int(x <= mid)
    if y:
        hi = mid
    else:
        lo = mid + 1
    while (lo ^ hi) < 16777216:
        if pos >= len(stream):
            raise ValueError("invalid range stream")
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
    err = (y - prob / 65536) * lr
    for j in range(a + 2):
        q = M[j]
        for k in range(p):
            W[q, k] += err * V[k]
    for j in range(d):
        st = state[j]
        x0 = (st & 4095) + 1 - y
        x1 = ((st >> 12) & 4095) + y
        if x0 + x1 >= 4094:
            x0 = (x0 + 1) >> 1
            x1 = (x1 + 1) >> 1
        co[idx[j]] = (st & 4278190080) + (x1 << 12) + x0
    return y


@njit(cache=True)
def _flush(t, stream):
    ar = t[0]
    p = ar[3]
    if p + 4 > len(stream):
        raise ValueError("output capacity")
    for j in range(4):
        stream[p + j] = (ar[0] >> (24 - 8 * j)) & 255
    return stream[:p + 4]


@njit(cache=True)
def _bitmap(x, rows, stream, enc, rate=.00019):
    t = _init(stream, enc)
    C = t[4]
    M = t[7]
    H, W = x.shape
    z = np.zeros((H + rows + 8, W + 12), np.int64)
    # Rolling patterns cover the mask boundary and the previous frame.
    off = rows + 8
    for r in range(H):
        j = r + off
        run = 0
        hist = 0
        b1 = b2 = b3 = 0
        lag = 0
        for c in range(W):
            i = c + 6
            b1 = ((b1 << 1) & 65535) | z[j - 1, i + 5]
            b2 = ((b2 << 1) & 65535) | z[j - 2, i + 5]
            b3 = ((b3 << 1) & 65535) | z[j - 3, i + 5]
            lag = ((lag << 1) & 65535) | z[j - rows, i + 5]
            l = hist & 1
            n = z[j - 1, i]
            nw = z[j - 1, i - 1]
            ne = z[j - 1, i + 1]
            x3 = (b1 >> 4) & 7
            x5 = (b1 >> 3) & 31
            y3 = (b2 >> 4) & 7
            y5 = (b2 >> 3) & 31
            x7 = (b1 >> 2) & 127
            y7 = (b2 >> 2) & 127
            trip = l + x3 * 2
            C[0] = 0
            C[1] = trip
            C[2] = hist & 15
            C[3] = x5
            C[4] = x7
            C[5] = x3 * 4 + (hist & 3)
            C[6] = x3 * 32 + y3 * 4 + (hist & 3)
            C[7] = x5 * 8 + (hist & 7)
            C[8] = x5 * 256 + y5 * 8 + (hist & 7)
            C[9] = x7 * 2048 + y7 * 16 + (hist & 15)
            C[10] = x5 + y5 * 32 + ((b3 >> 3) & 31) * 1024 + (hist & 15) * 32768
            C[11] = hist & 1023
            C[12] = x7 + (hist & 63) * 128
            C[13] = b1 & 2047
            C[14] = x3 + 8 * y3 + 64 * ((b3 >> 4) & 7) + 512 * (hist & 7)
            C[15] = l + 2 * n + 4 * z[j - 2, i] + 8 * z[j - 3, i] + 16 * z[j - 4, i]
            C[16] = trip * 512 + min(511, run)
            C[17] = min(63, run) + 64 * x7
            C[18] = trip + 16 * ((lag >> 3) & 31)
            C[19] = c + W * (r % rows)
            C[20] = x3 * W + c
            C[21] = trip * rows + r % rows
            C[22] = x5 + 32 * (hist & 7) + 256 * ((lag >> 3) & 31)
            C[23] = (hist & 15) * 256 + x5 + 32 * y3
            C[24] = trip + 16 * z[j - rows, i] + 32 * z[j - rows - 1, i] + 64 * z[j - rows + 1, i]
            C[25] = x7 + 128 * y3 + 1024 * (hist & 127)
            M[0] = trip
            M[1] = 32 + min(run, 31) + l * 32
            M[2] = 128 + x5 + (hist & 3) * 32
            M[3] = 256 + ((r % rows) >> 3) * 8 + l + 2 * n + 4 * nw
            M[4] = 768 + ((lag >> 4) & 7) * 16 + trip
            bit = _bit(stream, enc, t, int(x[r, c]), 26, 5, 0, rate)
            z[j, i] = bit
            run = run + 1 if l == bit else 1
            hist = ((hist << 1) | bit) & 65535
    if enc:
        return _flush(t, stream)
    x[:, :] = z[off:off + H, 6:6 + W]
    return stream


@njit(cache=True)
def _values(x, mask, rows, stream, enc, params, rate):
    w0, w1, w2, grad, hist = params
    t0 = _init(stream, enc)
    C = t0[4]
    M = t0[7]
    H, W = x.shape
    z = np.zeros((H + rows, W + 4), np.float64)
    err = np.zeros_like(z)

    for j in range(H):
        r = j + rows
        for col in range(W):
            v = x[j, col]
            i = col + 2
            if not mask[j, col]:
                continue
            l = z[r, i - 1]
            n = z[r - 1, i]
            d = z[r - 1, i - 1]
            t = z[r - 1, i + 1]
            b = z[r - rows, i]
            a = z[r, i - 2]
            u = z[r - 2, i]
            # Estimate the local moisture level from available neighbours.
            pred = 0.
            w = 0.
            e = 0.
            for y, wt in ((l, w0), (n, 1.), (d, w1), (t, w1 * 1.25), (b, w2)):
                if y > 0:
                    pred += y * wt
                    w += wt
            if n and l:
                pred = pred / max(w, .001)
                if d:
                    pred += grad * (.5 * (l + n) - d)
                if a:
                    pred += grad * .45 * (l - a)
                if u:
                    pred += grad * .45 * (n - u)
            elif w:
                pred = pred / w
            elif a:
                pred = a
            elif u:
                pred = u
            else:
                pred = 15.
            er = .4 * (err[r, i - 1] + err[r - 1, i]) + .15 * (err[r - 1, i - 1] + err[r - 1, i + 1])
            pred += hist * er
            pred = max(1., pred)
            for y, wt in ((l, w0), (n, 1.), (d, w1), (t, w1), (b, w2)):
                if y > 0:
                    e += abs(y - pred) * wt
            sc = e / max(.01, w) + .5 * (abs(err[r, i - 1]) + abs(err[r - 1, i])) if w else 12.
            nl = err[r, i - 1]
            nt = err[r - 1, i]
            nd = err[r - 1, i - 1]
            nu = err[r - 1, i + 1]
            nb = err[r - rows, i]
            ql = round(nl)
            qu = round(nt)
            activity = int(math.log2(1 + sc * 5) * 2)
            pat = int(l > 0) + 2 * int(n > 0) + 4 * int(d > 0) + 8 * int(t > 0) + 16 * int(b > 0)
            qq = min(63, max(0, round(pred / 1.5)))
            tex = round(min(31., (abs(nl) + abs(nt) + abs(nd) + abs(nu))))
            drift = round(min(31., max(-31., nl + nt + nd + nu)))
            T = round(pred - n) if n else 40
            L = round(pred - l) if l else 40
            D = round(pred - d) if d else 40
            B = round(pred - b) if b else 40
            U = round(pred - t) if t else 40
            C[0] = 0
            C[1] = pat
            C[2] = qq
            C[3] = activity
            C[4] = tex
            C[5] = drift
            C[6] = ql
            C[7] = qu
            C[8] = ql * 41 + qu
            C[9] = L
            C[10] = T
            C[11] = D
            C[12] = B
            C[13] = U
            C[14] = L * 41 + T
            C[15] = L * 41 + D
            C[16] = T * 41 + D
            C[17] = T * 41 + U
            C[18] = L * 41 + ql
            C[19] = T * 41 + qu
            C[20] = round(nd) * 41 + round(nu)
            C[21] = L * 41 * 41 + T * 41 + D
            C[22] = L * 41 * 41 + T * 41 + U
            C[23] = round(nb)
            C[24] = activity * 64 + qq
            C[25] = pat * 64 + qq
            C[26] = pat * 64 + activity
            C[27] = round(er * 4)
            C[28] = j % rows
            C[29] = col
            C[30] = (j % rows) * W + col
            C[31] = pat + drift * 64
            C[32] = tex + qq * 64
            C[33] = L - T
            C[34] = D - U
            C[35] = int(nl != 0) + 2 * int(nt != 0) + 4 * int(nd != 0) + 8 * int(nu != 0) + 16 * int(nb != 0)
            M[0] = pat
            M[1] = 64 + min(63, activity)
            M[2] = 128 + qq
            M[3] = 192 + tex
            M[4] = 256 + min(511, (j % rows) // 4)
            # The safety margin accounts for the final float32 conversion.
            target = round((v - pred) / 1.99998) if enc else 0
            if abs(target) > 32767:
                raise ValueError('residual overflow')
            val = 0
            while val < 11:
                M[5] = 768 + val
                if not _bit(stream, enc, t0, int(abs(target) > val), 36, 6, val, rate):
                    break
                val += 1
            if val >= 11:
                a0 = 1
                for i0 in range(14, -1, -1):
                    M[5] = 797
                    a0 = 2 * a0 + _bit(stream, enc, t0, (abs(target) >> i0) & 1, 4, 6, 32 + a0, rate)
                val = a0 - 32768
            if val:
                M[5] = 810 + min(5, val)
                if _bit(stream, enc, t0, int(target < 0), 36, 6, 20, rate):
                    val = -val
            z[r, i] = max(.00001, pred + val * 1.99998)
            err[r, i] = val
            if not enc:
                x[j, col] = z[r, i]
    if enc:
        return _flush(t0, stream)
    return stream


class MaskedMoisture(Codec):
    """Preserve missed observations and bound absolute error to 1 kg per square metre."""
    codec_id = "yihao.masked_moisture.v1"
    _weights = (4., 1.1, .31, .25, -.15)

    def encode(self, buf):
        a = np.asarray(buf)
        if a.dtype != np.float32 or a.ndim != 3 or not 2 <= a.shape[1] <= 1024 or not a.size:
            raise ValueError("expected nonempty (time, latitude, longitude) float32 data")
        values = a.reshape(-1, a.shape[2])
        mask = (~np.isnan(values)).astype(np.uint8)
        if np.any((values < 0) | (values > 128)):
            raise ValueError("the valid range is 0 to 128, or NaN")
        buf0 = np.empty(64 + values.size * 2, np.uint8)
        buf1 = np.empty(64 + values.size * 4, np.uint8)
        bits = _bitmap(mask, a.shape[1], buf0, True, .00032)
        data = _values(values, mask, a.shape[1], buf1, True, self._weights, .000145)
        header = struct.pack("<4I", *a.shape, len(bits))
        return np.frombuffer(header + bits.tobytes() + data.tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast('B')
        t, h, w, k = struct.unpack_from("<4I", src)
        if not (t and w and 2 <= h <= 1024) or not 4 <= k <= len(src) - 20:
            raise ValueError("invalid frame")
        z = np.full((t * h, w), np.nan, np.float32)
        mask = np.zeros(z.shape, np.uint8)
        _bitmap(mask, h, np.frombuffer(src[16:16 + k], np.uint8).copy(), False, .00032)
        _values(z, mask, h, np.frombuffer(src[16 + k:], np.uint8).copy(), False, self._weights, .000145)
        y = z.reshape(t, h, w)
        if out is not None:
            np.copyto(out, y)
            return out
        return y
