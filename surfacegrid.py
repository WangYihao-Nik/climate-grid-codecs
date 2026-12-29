"""Spatial prediction for continuous ERA5 surface measurements. Yihao WANG."""
import struct
import numpy as np
from numcodecs.abc import Codec
from maskedmoisture import _bitmap
from coastalgrid import _sea


class SurfaceGrid(Codec):
    """Real-valued surface fields with an optional lower bound at zero."""
    codec_id = "yihao.surface_grid.v1"

    def __init__(self, step, deadzone=.61, nonnegative=False):
        self.step = float(step)
        self.deadzone = float(deadzone)
        self.nonnegative = bool(nonnegative)
        if not np.isfinite(self.step) or self.step <= 0 or not .5 <= self.deadzone <= .99:
            raise ValueError("Invalid spatial quantizer")

    def encode(self, buf):
        x = np.asarray(buf)
        if x.dtype != np.float64 or x.ndim != 2 or not x.size or not 2 <= x.shape[0] <= 1024:
            raise ValueError("Expected a two-dimensional float64 field")
        if np.isinf(x).any() or (self.nonnegative and np.any(x < 0)):
            raise ValueError("Data outside the configured range")
        mask = ~np.isnan(x)
        work = np.empty(x.size * 12 + 64, dtype=np.uint8)
        bits = b""
        if not np.all(mask):
            bits = _bitmap(mask.astype(np.uint8), x.shape[0], work, True, .00032).tobytes()
        body, _ = _sea(x, mask, self.step, work, True, self.deadzone)
        header = struct.pack("<3I2d?", *x.shape, len(bits), self.step, self.deadzone, self.nonnegative)
        return np.frombuffer(header + bits + body.tobytes(), np.uint8)

    def decode(self, buf, out=None):
        src = memoryview(buf).cast("B")
        h, w, n, step, deadzone, nonnegative = struct.unpack_from("<3I2d?", src)
        if not (2 <= h <= 1024 and w and n <= len(src) - 33):
            raise ValueError("Invalid packet")
        if (step, deadzone, nonnegative) != (self.step, self.deadzone, self.nonnegative):
            raise ValueError("Mismatched configuration")
        mask = np.ones((h, w), dtype=np.uint8)
        if n:
            _bitmap(mask, h, np.frombuffer(src[29:29+n], np.uint8).copy(), False, .00032)
        valid = mask.astype(bool)
        payload = np.frombuffer(src[29+n:], np.uint8).copy()
        _, y = _sea(np.zeros((h, w)), valid, step, payload, False, deadzone)
        if nonnegative:
            y = np.maximum(0., y)
        y[~valid] = np.nan
        if out is not None:
            np.copyto(out, y)
            return out
        return y
