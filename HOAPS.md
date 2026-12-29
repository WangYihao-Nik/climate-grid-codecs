# HOAPS humidity with missing observations

**Yihao WANG**

[Climet challenge 01](https://github.com/climet-eu/compression-lab-notebooks/issues/47) measures how much a satellite field can be compressed while retaining every missing observation and limiting absolute error to 1 kg m⁻² on the remaining samples.

| Measurement | Local result |
|---|---:|
| Compression ratio | 95.46302051× |
| Original field | 25,804,800 bytes |
| Encoded bytes including mask and header | 270,312 |
| Total grid points | 6,451,200 |
| Missing observations preserved | 4,432,178 of 4,432,178 |
| Violations | 0 |
| Maximum absolute error | 0.99998856 kg m⁻² |

## Reproduce

The input is the first seven days of August 2020 from the [official HOAPS sample](https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/HOAPS/HOAPS_2020-08_6-hourly.nc). Run the following commands under Python 3.14.

```sh
python -m pip install -r requirements.txt
curl -fLO https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/HOAPS/HOAPS_2020-08_6-hourly.nc
python verify_moisture.py HOAPS_2020-08_6-hourly.nc
```

The verifier constructs a new decoder from the JSON configuration, supplies an empty output array, compares every mask entry and evaluates every valid observation. It counts the complete stream, including its header. [Recorded result](moisture_result.json)

## Notebook configuration

Put [maskedmoisture.py](maskedmoisture.py) on the Python path and use this in the compressor cell.

```python
from numcodecs import get_codec, register_codec
from maskedmoisture import MaskedMoisture

register_codec(MaskedMoisture)
codec = get_codec({"id": "yihao.masked_moisture.v1"})
print(codec.get_config())
```

## Method

Each frame has two kinds of information. The observation mask records exactly which samples exist. The codec compresses the mask losslessly by tracking local patterns along scan boundaries and the previous frame.

For each observed value, the codec predicts water vapour from available neighbours, the previous frame, local slopes and recent prediction errors. It rounds the difference to a step just under 2 kg m⁻² and reconstructs that sample before moving on. The encoder and decoder therefore see identical contexts. The half-step is slightly below the allowed absolute error to leave room for float32 rounding.

An online model blends several local probability estimates for each binary decision. An arithmetic coder stores the resulting decisions. The packet is self-contained and uses no fitted model.

## Attribution

The experiment uses the HOAPS example from the Online Laboratory for Data Compression in Climate Science and Meteorology. The verification script adapts the [Climet missing-value evaluation](https://github.com/climet-eu/compression-lab-notebooks/blob/main/04-challenges/01-nan-missing-values.ipynb) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It reports numbers in place of the notebook plots.
