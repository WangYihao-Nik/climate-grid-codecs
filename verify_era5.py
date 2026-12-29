"""Reconstruct and check selected ERA5 fields from the official byte-range index."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from numcodecs import Blosc, get_codec, register_codec
from compression_recommendations import Recommendations
from compression_requirement_checks import check_safety_requirements
from cloudfraction import CloudFraction
from scaledcloud import ScaledCloud
from classraster import ClassRaster
from surfacegrid import SurfaceGrid
from relativegrid import RelativeGrid
from coastalgrid import CoastalGrid
from eccodes import codes_new_from_message, codes_get, codes_get_array, codes_release

HERE = Path(__file__).resolve().parent
BASE = "https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/ERA5_07_2026/"
PRESSURE = "era5_pressure_50_500_850_1000_202607_3h.grib"
SINGLE = "era5_single_202607_6h.grib"


def read_public(filename, offset=None, size=None):
    if not filename.startswith(("era5_single_", "era5_pressure_")) or "/" in filename:
        raise ValueError("Unexpected index file name")
    args = ["curl", "--silent", "--show-error", "--fail", "--retry", "2",
            "--max-time", "60", "--max-filesize", str(size or 8000000)]
    if offset is not None:
        args.extend(["--range", f"{offset}-{offset + size - 1}"])
    raw = subprocess.run(args + [BASE + filename], capture_output=True, check=True).stdout
    if size is not None and len(raw) != size:
        raise ValueError("Incomplete range response")
    return raw


def coordinate(ref, name):
    meta = json.loads(ref[name + "/.zarray"])
    binary = base64.b64decode(ref[name + "/0"].removeprefix("base64:"))
    params = meta["compressor"]
    if params["id"] != "blosc":
        raise ValueError("Unexpected coordinate encoding")
    codec = Blosc.from_config({k: v for k, v in params.items() if k != "id"})
    return np.frombuffer(codec.decode(binary), meta["dtype"])


def load_sample(kind, variable, indices):
    """Read one GRIB message per level, never the complete monthly archive."""
    name = PRESSURE if kind == "pressure" else SINGLE
    if name == SINGLE:
        catalog = name + ".refs.json"
        if catalog not in indices:
            indices[catalog] = json.loads(read_public(catalog))
        ref_file = next(g["ref"] for g in indices[catalog]["groups"].values() if variable in g["variables"])
    else:
        ref_file = name + ".ref"
    if ref_file not in indices:
        indices[ref_file] = json.loads(read_public(ref_file))
    ref = indices[ref_file]
    descriptor = json.loads(ref[variable + "/.zarray"])
    attrs = json.loads(ref[variable + "/.zattrs"])
    times = coordinate(ref, "time").astype("datetime64[s]")
    slot = np.flatnonzero(times == np.datetime64("2026-07-15T12:00:00")).item()
    levels = coordinate(ref, "level").tolist() if name == PRESSURE else [None]
    result = []
    for idx, level in enumerate(levels):
        suffix = "" if level is None else f".{idx}"
        url, start, size = ref[f"{variable}/{slot}{suffix}.0.0"]
        if url != BASE + name or not 0 < size < 5000000:
            raise ValueError("Unexpected field reference")
        raw = read_public(name, start, size)
        gid = codes_new_from_message(raw)
        try:
            if (codes_get(gid, "validityDate"), codes_get(gid, "validityTime")) != (20260715, 1200):
                raise ValueError("Unexpected time")
            if codes_get(gid, "paramId") != attrs["paramId"]:
                raise ValueError("Unexpected variable")
            if level is not None and codes_get(gid, "level") != level:
                raise ValueError("Unexpected pressure level")
            a = codes_get_array(gid, "values").astype(descriptor["dtype"]).reshape(descriptor["shape"][-2:])
            if descriptor["fill_value"] is not None:
                a[a == descriptor["fill_value"]] = np.nan
            result.append(a)
        finally:
            codes_release(gid)
    return result[0] if name == SINGLE else np.stack(result)


def check(kind, var, x, config):
    codec = get_codec(dict(config))
    encoded = codec.encode(x)
    y = get_codec(json.loads(json.dumps(codec.get_config()))).decode(encoded)
    req = Recommendations.provide.search(markers={"grib-short-name": var, "level-kind": kind})
    if not req:
        raise ValueError("The selected variable has no active requirements")
    ok = check_safety_requirements(original=x, reconstructed=y, requirements=req)
    size = np.array(encoded).nbytes
    missing = int(np.count_nonzero(np.isnan(x) != np.isnan(y)))
    if isinstance(codec, ClassRaster) and x.tobytes() != y.tobytes():
        raise ValueError("Label mismatch for " + var)
    if not ok or missing:
        raise ValueError("Requirement check failed for " + var)
    return dict(ratio=x.nbytes / size, bytes=size, original=x.nbytes, mae=float(np.nanmean(np.abs(x - y))),
                passed=bool(ok), requirements=[r.humanise() for r in req], changed_nan=missing,
                sha256=hashlib.sha256(x.astype("<f8").tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variables", nargs="*", help="Only run the named fields, e.g. cc mp1")
    parser.add_argument(
        "--arrays",
        type=Path,
        help="Use previously exported .npy grids instead of the ECMWF range index")
    opts = parser.parse_args()
    register_codec(ScaledCloud)
    register_codec(ClassRaster)
    register_codec(SurfaceGrid)
    register_codec(RelativeGrid)
    register_codec(CloudFraction)
    register_codec(CoastalGrid)
    configs = json.loads((HERE / "era5_codecs.json").read_text())
    expected = json.loads((HERE / "era5_results.json").read_text())
    indices = {}
    for var in opts.variables or sorted(configs):
        row = configs[var]
        kind = row["level_kind"]
        if opts.arrays is None:
            x = load_sample(kind, var, indices)
        else:
            x = np.load(opts.arrays / (("pl-" if kind == "pressure" else "") + var + ".npy"), allow_pickle=False)
        result = check(kind, var, x, row["config"])
        if result["sha256"] != expected[var]["sha256"] or result["bytes"] != expected[var]["bytes"]:
            raise ValueError("Input checksum or bit count changed for " + var)
        print(var, result["bytes"], f"{result['ratio']:.8f}x", "passed", flush=True)


if __name__ == "__main__":
    main()
