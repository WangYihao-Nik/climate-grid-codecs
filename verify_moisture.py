"""Reproduce the Climet missing-value check using the official HOAPS file."""
from pathlib import Path
import hashlib
import json
import sys
import time

from numcodecs import get_codec, register_codec
import numpy as np
import xarray as xr

from maskedmoisture import MaskedMoisture

register_codec(MaskedMoisture)
path = Path(sys.argv[1] if len(sys.argv) > 1 else "HOAPS_2020-08_6-hourly.nc")
with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=True) as ds:
    da = ds["wvpa"].sel(time=slice("2020-08-01", "2020-08-07")).load()
codec = MaskedMoisture()
config = json.loads(json.dumps(codec.get_config()))
start = time.perf_counter()
encoded = codec.encode(da.values)
elapsed_encode = time.perf_counter() - start
start = time.perf_counter()
recovered = get_codec(config).decode(encoded, out=np.empty(da.shape, dtype=da.dtype))
elapsed_decode = time.perf_counter() - start
decoded = da.copy(data=recovered)


missing_errors = np.count_nonzero(np.isnan(da.values) != np.isnan(recovered))
error = np.abs(decoded - da)
violations = int(np.count_nonzero(xr.where(np.isnan(da), ~np.isnan(decoded), ~(error <= 1.0))))
size = np.array(encoded).nbytes
report = dict(
    author="Yihao WANG",
    codec=config,
    dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    field="wvpa",
    missing_values=int(np.count_nonzero(np.isnan(da.values))),
    changed_missing_values=int(missing_errors),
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
if violations or missing_errors:
    raise ValueError("missing-value check failed")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
