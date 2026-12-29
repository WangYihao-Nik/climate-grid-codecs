"""Extend bounded palettes to small mixing ratios. Yihao WANG."""
import struct
import numpy as np
from numcodecs.abc import Codec
from cloudfraction import CloudFraction


class ScaledCloud(Codec):
    """Move each cloud layer to a unit-scale binary grid before coding."""
    codec_id = "yihao.scaled_cloud.v1"

    def encode(self, buf):
        a = np.asarray(buf)
        if a.ndim != 3 or a.dtype != np.float64 or not a.size or a.min() < 0 or not np.isfinite(a).all():
            raise ValueError("Expected finite nonnegative float64 cloud layers")
        peaks = a.max(axis=(1, 2))
        shifts = np.where(peaks == 0, 0, -np.frexp(peaks)[1]).astype("<i2")
        # Scaling by a power of two is exact. It leaves the relative error unchanged.
        unit = np.ldexp(a, shifts[:, None, None])
        body = CloudFraction().encode(unit)
        header = struct.pack("<I", len(shifts)) + shifts.tobytes()
        return np.frombuffer(header + body.tobytes(), dtype=np.uint8)

    def decode(self, buf, out=None):
        raw = memoryview(buf).cast("B")
        n, = struct.unpack_from("<I", raw)
        if not n or 2*n+4 >= len(raw):
            raise ValueError("Malformed scale header")
        shifts = np.frombuffer(raw[4:4+2*n], "<i2")
        unit = CloudFraction().decode(raw[4+2*n:])
        if unit.shape[0] != n:
            raise ValueError("Unexpected number of cloud layers")
        result = np.ldexp(unit, -shifts[:, None, None])
        if out is not None:
            np.copyto(out, result)
            return out
        return result
