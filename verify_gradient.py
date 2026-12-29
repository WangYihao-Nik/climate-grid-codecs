"""Reproduce the Climet spatial-gradient check using the official NextGEMS file."""
from pathlib import Path
import hashlib
import json
import sys
import time

from numcodecs import get_codec, register_codec
import numpy as np
import xarray as xr

from loopgradient import LoopGradient

register_codec(LoopGradient)
path = Path(sys.argv[1] if len(sys.argv) > 1 else "NextGEMS_regridded_hus_025deg_steps_44_45.nc")
with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=True) as ds:
    da = ds["hus"].load()
codec = LoopGradient()
config = json.loads(json.dumps(codec.get_config()))
start = time.perf_counter()
encoded = codec.encode(da.values)
elapsed_encode = time.perf_counter() - start
start = time.perf_counter()
recovered = get_codec(config).decode(encoded)
elapsed_decode = time.perf_counter() - start
decoded = da.copy(data=recovered)


def gradient(field):
    span = (field.lon.roll(lon=-5) - field.lon.roll(lon=5)) % 360
    return (field.roll(lon=-5) - field.roll(lon=5)) / span


error = np.abs(gradient(decoded) - gradient(da))
violations = int(np.count_nonzero(~(error.values <= 1e-6)))
size = np.array(encoded).nbytes
report = dict(
    author="Yihao WANG",
    codec=config,
    dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    field="hus",
    samples=da.size,
    original_bytes=da.nbytes,
    encoded_bytes=size,
    compression_ratio=da.nbytes / size,
    max_abs_gradient_error=float(error.max()),
    violations=violations,
    max_abs_field_error=float(np.abs(decoded - da).max()),
    mean_abs_field_error=float(np.abs(decoded - da).mean()),
    encode_seconds=elapsed_encode,
    decode_seconds=elapsed_decode,
)
print(json.dumps(report, indent=2))
if violations or not np.all(np.isfinite(recovered)):
    raise ValueError("gradient check failed")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
