"""Optional CPU kernels. Build with make -C mc_native <backend> before use."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(None)
def _load(backend):
    if backend not in ("cpp", "fortran", "rust"):
        raise ValueError("Unknown native backend")
    try:
        function = ct.CDLL(str(Path(__file__).with_name(backend + ".so"))).propagate
    except OSError as exc:
        raise RuntimeError(f"Run make -C mc_native {backend} on Linux first: {exc}") from exc
    real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS, ALIGNED")
    index = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS, ALIGNED")
    complex_array = np.ctypeslib.ndpointer(np.complex128, flags="C_CONTIGUOUS, ALIGNED")
    function.argtypes = [ct.c_int]*4 + [ct.c_int64]*3 + [
        complex_array, real, real, real, real, index, index, real, index, index,
        real, index, real, ct.c_double, index, index, ct.c_int64, real, real, real, real, real]
    function.restype = ct.c_int
    return function


def _prefetch(stream):
    """Only this producer advances the RNG, preserving the serial trial order."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        item = next(stream, None)
        while item is not None:
            upcoming = pool.submit(next, stream, None)
            yield item
            item = upcoming.result()


def propagate(backend, setup, generate, workers, seed, progress, x, y, fit, inverse,
              masks, nominal_phase, factor, amp, delta, surfaces, rms):
    """Use private per-worker sums and fixed trial offsets for reproducible output order."""
    field, sigma, on, samples, cell, count, left, weight, fill, shift = setup
    shape = count.shape
    trials = len(amp)
    if (not count.size or max(shape) > np.iinfo(np.int32).max
            or any(np.shape(a) != shape for a in (x, y, nominal_phase))
            or any(np.shape(m) != shape or np.asarray(m).dtype != bool
                   or not np.any(m) for m in (fit, *masks)) or len(masks) == 0):
        raise ValueError("Expected nonempty boolean masks and matching coordinate grids")
    fn = _load(backend)
    # Pad the pseudoinverse with zeros outside the fitted annulus.
    geometry = np.zeros((6,) + shape)
    geometry[:3] = x, y, nominal_phase
    geometry[3:, fit] = inverse
    pixels = [np.flatnonzero(m) for m in masks]
    indices = np.concatenate(pixels).astype(np.int64, copy=False)
    ends = np.cumsum([0] + list(map(len, pixels)), dtype=np.int64)
    scale = 1.0 / count.ravel()[fill]
    start = 0
    batch = min(64, max(1, 524288 // max(field.size, count.size)))
    stream = generate(field, sigma, on, trials, seed, batch)
    if workers >= 3 and trials > batch:
        workers -= 1  # reserve a worker for the next set of NumPy draws
        stream = _prefetch(stream)
    print(f"[MC] {backend} trial kernel / FFTW / OpenMP ({workers} compute threads)")
    sums = np.zeros((workers, 3) + shape)
    for draws, phase, gain in stream:
        n = len(draws)
        part = slice(start, start+n)
        status = fn(min(workers, n), n, *shape, field.size, samples.size, on.size,
                    field, sigma, draws, phase, gain, samples, left, weight, cell,
                    fill, scale, shift, geometry, factor, indices, ends, len(masks),
                    amp[part], delta[part], surfaces[part], rms[part], sums)
        if status:
            raise RuntimeError(f"MC kernel failed ({status}), check FFTW and available memory")
        if progress is not None:
            for done in range(start+1, start+n+1):
                progress(done, trials)
        start += n
    re, im, branches = sums.sum(axis=0)
    return re + 1j*im, branches
