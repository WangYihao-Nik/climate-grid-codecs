"""Reproduce the Climet relative-error check on accumulated precipitation."""
from pathlib import Path
import hashlib
import json
import sys
import time

from numcodecs import get_codec, register_codec
import numpy as np
import xarray as xr

from cumulativerain import CumulativeRain

register_codec(CumulativeRain)
path = Path(sys.argv[1] if len(sys.argv) > 1 else "hplp_sfc_regridded_tp_025deg_steps_228_240.nc")
with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=True) as ds:
    da = ds["tp"].load()
codec = CumulativeRain()
config = json.loads(json.dumps(codec.get_config()))
start = time.perf_counter()
encoded = codec.encode(da.values)
elapsed_encode = time.perf_counter() - start
start = time.perf_counter()
recovered = get_codec(config).decode(encoded, out=np.empty(da.shape, dtype=da.dtype))
elapsed_decode = time.perf_counter() - start
decoded = da.copy(data=recovered)


zero_errors = np.count_nonzero((da.values == 0) != (recovered == 0))
error = np.abs(decoded - da)
violations = int(np.count_nonzero(~(error <= np.abs(da) * .01)))
rel = (error / np.abs(da).where(da != 0)).values
size = np.array(encoded).nbytes
report = dict(
    author="Yihao WANG",
    codec=config,
    dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    field="tp",
    zeros=int(np.count_nonzero(da.values == 0)),
    changed_zeros=int(zero_errors),
    max_relative_error=float(np.nanmax(rel)),
    samples=da.size,
    original_bytes=da.nbytes,
    encoded_bytes=size,
    compression_ratio=da.nbytes / size,
    violations=violations,
    max_abs_field_error=float(np.abs(decoded - da).max()),
    mean_abs_field_error=float(np.abs(decoded - da).mean()),
    encode_seconds=elapsed_encode,
    decode_seconds=elapsed_decode,
)
print(json.dumps(report, indent=2))
if violations or zero_errors:
    raise ValueError("relative-error check failed")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
