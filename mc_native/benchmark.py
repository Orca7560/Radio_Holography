"""Replay one Holography.py --mc-save-inputs snapshot; no file I/O in the timer."""
import argparse
import contextlib
import io
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy

import holography_mc as mc
import mc_native


def load_inputs(path):
    with np.load(path, allow_pickle=False) as f:
        args = {key: f[key] for key in ("field", "sigma", "times", "on_indices",
                                        "measurement_indices", "x", "y", "fit_mask", "rms_masks")}
        args.update(layout=(f["cell"], f["count"], f["nearest"]), wavelength=f["wavelength"].item(),
                    method=f["method"].item(), linear_fit=f["linear_fit"].item(), normalize_amplitude=True)
    return args


def verify(reference, actual):
    """Check all outputs, including trial order and the discontinuous phase branches."""
    if actual.keys() != reference.keys():
        raise AssertionError("Missing Monte Carlo outputs")
    errors = {}
    for key, expected in reference.items():
        value = actual[key]
        if value.shape != expected.shape or not np.isfinite(value).all():
            raise AssertionError(f"Invalid array: {key}")
        if key == "phase_branch_change_fraction":
            np.testing.assert_array_equal(value, expected)
        dif = value - expected
        if key == "raw_phase_mean_rad":
            dif = np.arctan2(np.sin(dif), np.cos(dif))
        errors[key] = float(np.max(np.abs(dif)))
        # Circular SD is ill-conditioned as the resultant approaches one.
        limit = 1e-7 if key == "raw_phase_circular_std_rad" else 1e-9
        if not errors[key] <= limit:
            raise AssertionError(f"{key}: {errors[key]:g} > {limit:g}")
    return errors


def timed(args, name):
    # Also record native time separately from shared random draws and statistics.
    elapsed = 0.0
    if name in ("numpy", "auto"):
        timer = contextlib.nullcontext()
    else:
        kernel = mc_native._load(name)

        def measure(*params):
            nonlocal elapsed
            start = time.perf_counter()
            ret = kernel(*params)
            elapsed += time.perf_counter() - start
            return ret

        timer = patch.object(mc_native, "_load", lambda _: measure)
    with timer, contextlib.redirect_stdout(io.StringIO()) as log:
        start = time.perf_counter()
        result = mc.run_monte_carlo(**args, backend=name)
        seconds = time.perf_counter() - start
    if name == "auto" and ("C++ / FFTW" not in log.getvalue() or "continuing" in log.getvalue()):
        raise RuntimeError("Existing C++ accelerator unavailable; omit auto to skip it")
    return result, seconds, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backends", nargs="+", choices=("numpy", "auto", "cpp", "fortran", "rust"),
                        default=["numpy", "auto", "cpp", "fortran", "rust"])
    parser.add_argument("--json", type=Path)
    opt = parser.parse_args()
    if opt.repeat < 1 or opt.workers < 1 or opt.trials < 2 or opt.seed < 0:
        parser.error("Require positive repeat/workers, trials >= 2, seed >= 0")
    args = load_inputs(opt.inputs)
    if args["method"] != "linear" or args["linear_fit"]:
        parser.error("Use a snapshot with linear interpolation of ON phases and amplitudes")
    os.environ["HOLOGRAPHY_MC_WORKERS"] = str(opt.workers)
    args.update(trials=opt.trials, seed=opt.seed)
    candidates = list(dict.fromkeys(opt.backends))
    report = dict(trials=opt.trials, seed=opt.seed, workers=opt.workers, repeat=opt.repeat,
                  shape=args["x"].shape, points=len(args["field"]), samples=len(args["measurement_indices"]),
                  on_count=len(args["on_indices"]), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, results={}, order=[])
    ref, _, _ = timed(args, "numpy")
    for name in candidates:
        warmup, _, _ = timed(args, name)
        report["results"][name] = dict(max_abs=verify(ref, warmup), seconds=[], kernel_seconds=[])
        del warmup
    print("All outputs verified against NumPy.", flush=True)
    rng = random.Random(opt.seed)
    for _ in range(opt.repeat):
        rng.shuffle(candidates)
        report["order"].append(candidates.copy())
        for name in candidates:
            result, seconds, kernel = timed(args, name)
            row = report["results"][name]
            row["seconds"].append(seconds)
            if kernel:
                row["kernel_seconds"].append(kernel)
            del result
    for name, row in report["results"].items():
        row["median"] = statistics.median(row["seconds"])
        kernel = row["kernel_seconds"]
        row["kernel_median"] = statistics.median(kernel) if kernel else None
        print(f"{name:8s} median {row['median']:.6f} s  native {row['kernel_median'] or '-'}")
    if opt.json:
        opt.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
