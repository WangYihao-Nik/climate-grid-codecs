# Climate grid codecs

**Yihao WANG**

These benchmark codecs use different error criteria. Each ratio counts the complete payload, including all metadata in the packet.

| Challenge | Dataset | Ratio | Violations |
|---|---|---:|---:|
| [Missing observations](HOAPS.md) | HOAPS satellite water vapour | 95.4630× | 0 |
| [Pointwise relative error](RAIN.md) | Accumulated precipitation | 27.6030× | 0 |
| [Longitude gradient](#closed-loop-gradient-coding) | NextGEMS specific humidity | 11.2674× | 0 |

## ERA5

The [ERA5 evaluation](ERA5.md) covers 5 pressure-level and 35 single-level variables at the default time step. Each entry passes the variable-specific requirements. The two entry tables include the Python cells for reconstructing each configuration.

* [Pressure levels](submission-pressure.csv)
* [Single levels](submission-single.csv)

## Closed-loop gradient coding

This is a reproducible entry for the [Climet spatial gradient challenge](https://github.com/climet-eu/compression-lab-notebooks/issues/49). The task is to compress two specific-humidity grids while keeping the error in the longitudinal gradient within 0.000001 at every grid point.

| Measurement | Local result |
|---|---:|
| Compression ratio | 11.267443611× |
| Original field | 16,611,840 bytes |
| Encoded stream including all headers and anchors | 1,474,322 bytes |
| Grid points checked | 2,076,480 |
| Violations | 0 |
| Maximum absolute gradient error | 9.999994326926064 × 10⁻⁷ |
| Maximum absolute field error | 2.414240262337171 × 10⁻⁵ |

The method is lossy. The challenge constrains the longitudinal gradient. A downstream calculation that depends on individual field values may require a separate tolerance.

### Reproduce the result

Use Python 3.14 and the tested dependencies. The following commands download the [official NextGEMS sample](https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/NextGEMS_EW3_ICON_ngc4008/NextGEMS_regridded_hus_025deg_steps_44_45.nc) from ECMWF.

```sh
python -m pip install -r requirements.txt
curl -fLO https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/NextGEMS_EW3_ICON_ngc4008/NextGEMS_regridded_hus_025deg_steps_44_45.nc
python verify_gradient.py NextGEMS_regridded_hus_025deg_steps_44_45.nc
```

The verifier loads the full original field, instantiates a fresh decoder from JSON, counts the complete packet, and checks all grid points. The first run includes compilation of numerical routines. [Recorded measurements](gradient_result.json) include the SHA-256 of the source dataset.

### Notebook configuration

Place [loopgradient.py](loopgradient.py) on the Python path. In the compressor cell of the [original notebook](https://github.com/climet-eu/compression-lab-notebooks/blob/main/04-challenges/03-spatial-gradient.ipynb), use

```python
from numcodecs import get_codec, register_codec
from loopgradient import LoopGradient

register_codec(LoopGradient)
codec = get_codec({"id": "yihao.loop_gradient.v1", "stride": 10, "spacing": 0.25, "tolerance": 1e-6})
print(codec.get_config())
```

### How it works

1. The check compares two longitudes ten columns apart. Following those jumps around the world partitions each 1,440-column row into ten loops of 144 samples. The exact differences sum to zero on each loop.
2. Independently rounding the differences could introduce drift. For each loop, the encoder finds a common fractional shift so the mean of the rounded symbols equals that shift. The decoder can then infer the shift directly from the symbols. Subtracting it closes each loop. The quantization interval includes a small allowance for numerical rounding.
3. A recursive least-squares predictor adapts to the already decoded part of the map. An arithmetic coder encodes signed prediction errors, adapting to local variability.
4. Integration recovers each loop up to a constant. The stream carries its quantized mean so the decoder can restore the original absolute humidity scale.

The decoder uses only the packet and the public configuration. It does not read the input dataset or any fitted model.

### Attribution

The experiment uses the Online Laboratory for Data Compression in Climate Science and Meteorology and its NextGEMS example. The verification script adapts the [Climet evaluation](https://github.com/climet-eu/compression-lab-notebooks/blob/main/04-challenges/03-spatial-gradient.ipynb) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It replaces the interactive plots with numerical comparisons and a command-line report.
