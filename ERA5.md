# ERA5 grid compression algorithms

**Yihao WANG**

These entries use the default 15 July 2026, 12:00 UTC sample from the Climet Online Laboratory. The [pressure-level challenge](https://github.com/climet-eu/compression-lab-notebooks/issues/56) uses four levels at 50, 500, 850 and 1000 hPa. Each [single-level entry](https://github.com/climet-eu/compression-lab-notebooks/issues/57) uses one two-dimensional grid.

The [pressure results](https://docs.google.com/spreadsheets/d/1hWxSr-A9Z5EOpK0ri9UCXKAgJ-WXeG828PTLzw3ZHNo/edit?gid=870116159#gid=870116159) and [single-level results](https://docs.google.com/spreadsheets/d/1hWxSr-A9Z5EOpK0ri9UCXKAgJ-WXeG828PTLzw3ZHNo/edit?gid=552467493#gid=552467493) are maintained by the challenge organizers.

These are local measurements using version 0.1.0b2 of `compression-recommendations` and `compression-requirement-checks`. All 40 entries passed the checks assigned to their variable. Each ratio divides the float64 input size by the entire output packet size, including headers, palettes, scaling factors and missing-value maps where applicable. Every missing value was preserved. Pressure grids contain four 721 × 1440 layers. Wave-model grids contain 361 × 720 cells, while the remaining single-level grids contain 721 × 1440 cells.

| Variable | ERA5 field | Level kind | Codec | Original bytes | Encoded bytes | Ratio |
|---|---|---|---|---:|---:|---:|
| cc | Fraction of cloud cover | pressure | CloudFraction | 33,223,680 | 398,763 | 83.31686× |
| ciwc | Specific cloud ice water content | pressure | ScaledCloud | 33,223,680 | 307,959 | 107.88345× |
| clwc | Specific cloud liquid water content | pressure | ScaledCloud | 33,223,680 | 436,150 | 76.17489× |
| crwc | Specific rain water content | pressure | ScaledCloud | 33,223,680 | 346,457 | 95.89554× |
| cswc | Specific snow water content | pressure | ScaledCloud | 33,223,680 | 321,047 | 103.48541× |
| avg_ishf | Time-mean surface sensible heat flux | single | SurfaceGrid | 8,305,920 | 438,267 | 18.95173× |
| avg_sdlwrf | Time-mean surface downward long-wave radiation flux | single | SurfaceGrid | 8,305,920 | 350,834 | 23.67479× |
| avg_slhtf | Time-mean surface latent heat flux | single | SurfaceGrid | 8,305,920 | 497,338 | 16.70075× |
| avg_snlwrf | Time-mean surface net long-wave radiation flux | single | SurfaceGrid | 8,305,920 | 402,094 | 20.65666× |
| avg_tnlwrf | Time-mean top net long-wave radiation flux | single | SurfaceGrid | 8,305,920 | 310,341 | 26.76385× |
| blh | Boundary layer height | single | SurfaceGrid | 8,305,920 | 215,751 | 38.49771× |
| dl | Lake total depth | single | SurfaceGrid | 8,305,920 | 831,311 | 9.99135× |
| dwi | 10 metre wind direction | single | CoastalGrid | 2,079,360 | 94,873 | 21.91730× |
| dwww | Wave spectral directional width for wind waves | single | CoastalGrid | 2,079,360 | 40,179 | 51.75241× |
| hmax | Envelop-maximum individual wave height | single | CoastalGrid | 2,079,360 | 35,923 | 57.88381× |
| ishf | Instantaneous surface sensible heat net flux | single | SurfaceGrid | 8,305,920 | 427,546 | 19.42696× |
| lspf | Large-scale precipitation fraction | single | RelativeGrid | 8,305,920 | 352,910 | 23.53552× |
| mdts | Mean direction of total swell | single | CoastalGrid | 2,079,360 | 68,798 | 30.22413× |
| mp1 | Mean wave period based on first moment | single | CoastalGrid | 2,079,360 | 41,542 | 50.05440× |
| mp2 | Mean zero-crossing wave period | single | CoastalGrid | 2,079,360 | 43,194 | 48.14002× |
| mpts | Mean period of total swell | single | CoastalGrid | 2,079,360 | 44,194 | 47.05073× |
| mpww | Mean period of wind waves | single | CoastalGrid | 2,079,360 | 66,255 | 31.38420× |
| mwd | Mean wave direction | single | CoastalGrid | 2,079,360 | 58,663 | 35.44585× |
| mwp | Mean wave period | single | CoastalGrid | 2,079,360 | 38,303 | 54.28713× |
| p1ps | Mean wave period based on first moment for swell | single | CoastalGrid | 2,079,360 | 46,980 | 44.26054× |
| p2ps | Mean wave period based on second moment for swell | single | CoastalGrid | 2,079,360 | 49,268 | 42.20508× |
| p2ww | Mean wave period based on second moment for wind waves | single | CoastalGrid | 2,079,360 | 56,844 | 36.58011× |
| ptype | Precipitation type | single | ClassRaster | 8,305,920 | 29,311 | 283.37211× |
| sdfor | Standard deviation of filtered subgrid orography (climatological) | single | RelativeGrid | 8,305,920 | 125,480 | 66.19318× |
| shts | Significant height of total swell | single | CoastalGrid | 2,079,360 | 32,297 | 64.38245× |
| shww | Significant height of wind waves | single | CoastalGrid | 2,079,360 | 43,053 | 48.29768× |
| slhf | Time-integrated surface latent heat net flux | single | SurfaceGrid | 8,305,920 | 348,905 | 23.80568× |
| slt | Soil type | single | ClassRaster | 8,305,920 | 19,885 | 417.69776× |
| sshf | Time-integrated surface sensible heat net flux | single | SurfaceGrid | 8,305,920 | 292,784 | 28.36876× |
| sst | Sea surface temperature | single | SurfaceGrid | 8,305,920 | 277,337 | 29.94883× |
| swh | Significant height of combined wind waves and swell | single | CoastalGrid | 2,079,360 | 25,327 | 82.10053× |
| tmax | Period corresponding to maximum individual wave height | single | CoastalGrid | 2,079,360 | 39,739 | 52.32542× |
| tvh | Type of high vegetation | single | ClassRaster | 8,305,920 | 15,693 | 529.27547× |
| tvl | Type of low vegetation | single | ClassRaster | 8,305,920 | 21,001 | 395.50117× |
| z | Geopotential | single | SurfaceGrid | 8,305,920 | 251,412 | 33.03709× |

[Configurations](era5_codecs.json) · [Results, error measurements and source-array checksums](era5_results.json) · [Verification script](verify_era5.py)

## Reproduce

Use Python 3.14 with curl on the command path. The verifier reads the public ECMWF index and requests only the byte ranges for the selected GRIB messages. It checks the variable, timestamp and level before reconstructing the array.

```sh
python -m pip install -r requirements-era5.txt
python verify_era5.py cc ciwc dwi slt avg_ishf
```

Omit the variable names to check the full table. The verifier reconstructs each codec from JSON and applies the organizer's check to the complete grid. The first run compiles the numerical routines. To use a locally exported NumPy array, add `--arrays DIRECTORY`. Use names such as `pl-cc.npy` and `pl-ciwc.npy` for pressure samples and `dwi.npy` or `slt.npy` for single-level samples. The verifier checks the byte count and the SHA-256 digest of the source grid in row-major, little-endian float64 format.

## Notebook use

Keep the Python files on the import path. In the original notebook's compressor cell, select an entry by its variable name. Adjust the relative path to the configuration file if necessary.

```python
import json
from pathlib import Path
from numcodecs import get_codec, register_codec
from cloudfraction import CloudFraction
from coastalgrid import CoastalGrid
from scaledcloud import ScaledCloud
from classraster import ClassRaster
from surfacegrid import SurfaceGrid
from relativegrid import RelativeGrid

for cls in (CloudFraction, ScaledCloud, CoastalGrid, ClassRaster, SurfaceGrid, RelativeGrid):
    register_codec(cls)
config = json.loads(Path("era5_codecs.json").read_text())[VARIABLE]["config"]
codec = get_codec(config)
print(codec.get_config())
```

## Algorithms

**Cloud fraction.** The [pressure codec](cloudfraction.py) detects the binary precision used by each layer. It merges adjacent source levels only when their allowed 1% intervals intersect. The midpoint of the intersection becomes the reconstruction. A separate bitmap identifies zeros. A predictor trained during decoding estimates nearby palette indices, and an adaptive arithmetic coder stores the corrections. The pressure result passed both the pointwise relative-error bound and the unit-interval constraint.

**Cloud water and ice.** [ScaledCloud](scaledcloud.py) normalizes each pressure layer with an exact power of two before calling CloudFraction. The inverse scaling preserves the relative-error criterion. The packet includes the exponents. This applies to the cloud ice, liquid water, rain and snow water fields.

**Categorical labels.** [ClassRaster](classraster.py) stores the label palette in frequency order. For each pixel, it tries the previous label and then uses nearby labels to rank the remaining possibilities. The arithmetic coder learns the rank probabilities from local boundaries and run lengths. The four rasters for high and low vegetation type, soil type and precipitation type passed an additional byte-for-byte test after decoding to float64.

**Coastal fields.** The [single-level codec](coastalgrid.py) separates the exact mask from the observed values. It predicts the next point with recursive least squares on already decoded spatial gradients. When a coastline cuts through that neighbourhood, the predictor uses whichever adjacent observations remain. Near-zero prediction errors receive their own quantization interval. A context model learns how many bits the corrections usually require. The implementation shares the bitmap and arithmetic coding routines in [maskedmoisture.py](maskedmoisture.py).

**Relative error on surface fields.** [RelativeGrid](relativegrid.py) finds a common binary lattice for a two-dimensional field, intersects the pointwise relative intervals of adjacent lattice values and represents each interval by its midpoint. It transmits the lattice range, scaling exponent, tolerance and zero map. It uses the spatial palette coder from CloudFraction.

**Continuous surface fields.** [SurfaceGrid](surfacegrid.py) adapts the coastal predictor to signed measurements, including heat flux. It omits the bitmap for complete grids and optionally enforces a lower bound of zero. The packet stores the quantization step, zero interval and sign setting.

ClassRaster is lossless. The other methods permit errors within the corresponding requirements. Settings were tuned on the default sample and need a fresh check for other dates. These results apply only to the listed fields and timestamp.

## Data and evaluation

The source fields are ERA5 data from ECMWF provided through the ESiWACE Online Laboratory. The [pressure notebook](https://github.com/climet-eu/compression-lab-notebooks/blob/main/04-challenges/04-era5-pressure.ipynb) and [single-level notebook](https://github.com/climet-eu/compression-lab-notebooks/blob/main/04-challenges/05-era5-single.ipynb) define the selections and checks. The verification script adapts the Climet evaluation under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and replaces plot rendering with a byte count, a source-array checksum and a pass check. It uses ecCodes to read the GRIB messages indexed by the laboratory.
