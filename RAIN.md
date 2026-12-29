# Cumulative rainfall with a pointwise relative-error bound

**Yihao WANG**

[Climet challenge 02](https://github.com/climet-eu/compression-lab-notebooks/issues/48) asks for a compressed precipitation field with at most 1% relative error at each sample. A zero rainfall value must remain zero.

| Measurement | Local result |
|---|---:|
| Compression ratio | 27.60303882× |
| Original bytes | 16,611,840 |
| Complete encoded stream | 601,812 bytes |
| Grid points checked | 2,076,480 |
| Original zeros retained | 55,486 of 55,486 |
| Violations | 0 |
| Maximum relative error | 0.999998935% |

## Reproduce

The verifier uses both time steps of the [official HPLP precipitation sample](https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/hplp/hplp_sfc_regridded_tp_025deg_steps_228_240.nc). Run with Python 3.14 from the repository directory.

```sh
python -m pip install -r requirements.txt
curl -fLO https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/hplp/hplp_sfc_regridded_tp_025deg_steps_228_240.nc
python verify_rain.py hplp_sfc_regridded_tp_025deg_steps_228_240.nc
```

The check re-creates the decoder from JSON and compares every grid point, including zeros. [Recorded result](rain_result.json)

## Notebook configuration

Keep [cumulativerain.py](cumulativerain.py) and [maskedmoisture.py](maskedmoisture.py) together on the Python path. The two codecs share the arithmetic coder and bitmap routines. Use the following in the compressor cell.

```python
from numcodecs import get_codec, register_codec
from cumulativerain import CumulativeRain

register_codec(CumulativeRain)
codec = get_codec({"id": "yihao.cumulative_rain.v1"})
print(codec.get_config())
```

## Method

This codec accepts two nonnegative, nondecreasing cumulative-precipitation fields. It would be inappropriate for independent instantaneous rainfall measurements that can decrease.

The stream first codes both exact zero masks. For positive rainfall the encoder works on a logarithmic scale. A step of log((1 + ε)/(1 − ε)) and a reconstruction multiplier of √(1 − ε²) bound the ratio of reconstructed to original values between 1 − ε and 1 + ε. The implementation sets ε slightly below 0.01.

An online least-squares model predicts the initial grid using spatial differences. The next grid is encoded relative to that reconstructed first grid. The codec exploits monotonic accumulation by assigning short codes to unchanged observations and omitting impossible changes. Adaptive arithmetic coding stores the residuals. The packet includes shapes and stream lengths.

## Attribution

The verification script adapts the [Climet relative-error evaluation](https://github.com/climet-eu/compression-lab-notebooks/blob/main/04-challenges/02-relative-error-bound.ipynb) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The command-line report replaces the original plots with numerical checks. The field is provided by the Online Laboratory for Data Compression in Climate Science and Meteorology.
