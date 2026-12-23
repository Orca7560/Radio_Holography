"""Shared numerical steps and thermal-noise Monte Carlo for Holography.py."""
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from scipy.interpolate import griddata, CubicSpline, PchipInterpolator


def interpolate_on_reference(times, on_times, values, method):
    if method == 'linear':
        return np.interp(times, on_times, values)
    if method not in ('cubic', 'pchip'):
        raise ValueError(f'Unknown ON interpolation method: {method}')
    if np.any(np.diff(on_times) <= 0) or len(on_times) < (4 if method == 'cubic' else 2):
        raise ValueError(f'{method} requires sufficient distinct, increasing ON epochs')
    origin = on_times[0]
    nodes = on_times - origin
    points = np.clip(times - origin, nodes[0], nodes[-1])
    interpolator = CubicSpline if method == 'cubic' else PchipInterpolator
    return interpolator(nodes, values)(points)


def calibrate_phase(field, times, on_indices, linear_fit=False, method="linear"):
    """Re-estimate the ON reference; return corrected field, reference, slope."""
    corrected = np.asarray(field, dtype=complex).copy()
    if len(on_indices) < 2:
        if linear_fit:
            raise ValueError('Linear ON fitting requires at least two ON points.')
        return corrected, None, None
    phases = np.unwrap(np.angle(corrected[on_indices]))
    slope = None
    if linear_fit:
        relative = times[on_indices] - times[on_indices[0]]
        if np.unique(relative).size < 2:
            raise ValueError('Linear ON fitting requires distinct ON epochs.')
        slope, intercept = np.polyfit(relative, phases, 1)
        reference = slope * (times - times[on_indices[0]]) + intercept
    else:
        reference = interpolate_on_reference(times, times[on_indices], phases, method)
    corrected *= np.exp(-1j * reference)
    return corrected, reference, slope


def calibrate_amplitude(field, times, on_indices, method="linear"):
    """Normalize by the linearly interpolated ON amplitude (endpoint hold)."""
    corrected = np.asarray(field, dtype=complex).copy()
    if len(on_indices) < 2:
        raise ValueError('ON amplitude normalization requires at least two ON points.')
    on_times = np.asarray(times)[on_indices]
    amplitudes = np.abs(corrected[on_indices])
    if not np.all(np.diff(on_times) > 0):
        raise ValueError('ON amplitude normalization requires increasing distinct ON epochs.')
    if not np.all(np.isfinite(amplitudes) & (amplitudes > 0)):
        raise ValueError('ON amplitudes must be finite and positive.')
    reference = interpolate_on_reference(times, on_times, amplitudes, method)
    if not np.all(np.isfinite(reference) & (reference > 0)):
        raise ValueError("Interpolated ON amplitudes must be finite and positive.")
    return corrected / reference, reference


def regular_grid_axis(values, step):
    """Anchor the lattice to the most common sampling phase, not a partial edge exposure."""
    values = np.asarray(values, dtype=float)
    # Identify the dominant phase modulo the grid interval; tolerate PRD rounding.
    phases = np.remainder(values / step, 1.0)
    bins_per_step = 1000
    bins = np.rint(phases * bins_per_step).astype(int) % bins_per_step
    mode = np.bincount(bins, minlength=bins_per_step).argmax()
    reference = mode / bins_per_step
    residual = (phases[bins == mode] - reference + 0.5) % 1.0 - 0.5
    origin = (reference + np.median(residual)) * step
    indices = np.rint((values - origin) / step).astype(int)
    return origin + step * np.arange(indices.min(), indices.max() + 1)


def grid_layout(az, el, x_axis, y_axis):
    """Cache exactly the nearest-cell assignment and nearest gap filling."""
    ix = np.array([np.argmin(np.abs(x_axis - value)) for value in az])
    iy = np.array([np.argmin(np.abs(y_axis - value)) for value in el])
    shape = (len(y_axis), len(x_axis))
    cell = iy * shape[1] + ix
    count = np.bincount(cell, minlength=np.prod(shape)).reshape(shape)
    occupied = count > 0
    observed = np.flatnonzero(occupied)
    yy, xx = np.where(occupied)
    all_y, all_x = np.mgrid[:shape[0], :shape[1]]
    nearest = griddata((yy, xx), observed, (all_y, all_x), method='nearest').astype(int)
    return cell, count, nearest


def average_grid(values, layout):
    cell, count, nearest = layout
    sums = np.zeros(count.size, dtype=np.asarray(values).dtype)
    np.add.at(sums, cell, values)
    raw = np.zeros(count.size, dtype=sums.dtype)
    occupied = count.ravel() > 0
    raw[occupied] = sums[occupied] / count.ravel()[occupied]
    return raw[nearest], raw.reshape(count.shape)


def aperture_from_beam(beam):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(beam)))


def correct_aperture_phase(field):
    """Preserve the existing +/-135 degree, 180 degree correction exactly."""
    return _fold_phase(np.asarray(np.angle(field)))


def _fold_phase(phase):
    """Fold a newly allocated phase array in place."""
    threshold = np.deg2rad(135)
    phase[phase > threshold] -= np.pi
    phase[phase < -threshold] += np.pi
    return phase


def remove_phase_tilt(phase, x, y, fit_mask):
    matrix = np.c_[x[fit_mask].ravel(), y[fit_mask].ravel(), np.ones(np.count_nonzero(fit_mask))]
    coefficients, _, _, _ = np.linalg.lstsq(matrix, phase[fit_mask].ravel(), rcond=None)
    plane = coefficients[0] * x + coefficients[1] * y + coefficients[2]
    return phase - plane, plane, coefficients


def quadrature_sigma(amplitude, snr, snr_definition):
    """Convert SNR to per-quadrature SD, leaving unusable measurements as NaN."""
    factor = {"quadrature": 1.0, "mean-amplitude": np.sqrt(2 / np.pi)}[snr_definition]
    amplitude, snr = np.asarray(amplitude, dtype=float), np.asarray(snr, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sigma = factor * amplitude / snr
    valid = np.isfinite(snr) & (snr > 0) & np.isfinite(sigma) & (sigma > 0)
    return np.where(valid, sigma, np.nan)


def zero_fill_mask(amplitude, snr, length):
    """corr_fringe marks out-of-range grid points with zero exposure, Amp and SNR."""
    return (np.asarray(length) == 0) & (np.asarray(amplitude) == 0) & (np.asarray(snr) == 0)


def noise_sigmas(amplitude, snr, length, snr_definition="quadrature", *, allow_missing=False):
    """Estimate per-quadrature SD, filling invalid estimates from equal exposures."""
    if snr_definition not in ("quadrature", "mean-amplitude"):
        raise ValueError(f"Unknown SNR definition: {snr_definition}")
    amplitude, length = np.asarray(amplitude, dtype=float), np.asarray(length, dtype=float)
    fixed = zero_fill_mask(amplitude, snr, length)
    if not np.all(np.isfinite(amplitude) & (amplitude >= 0) & np.isfinite(length) & ((length > 0) | fixed)):
        raise ValueError('Monte Carlo requires finite nonnegative Amp and positive Length.')
    sigma = quadrature_sigma(amplitude, snr, snr_definition)
    sigma[fixed] = 0.0
    valid = np.isfinite(sigma)
    imputed = ~valid
    for index in np.flatnonzero(imputed):
        peers = valid & np.isclose(length, length[index], rtol=0, atol=1e-6)
        if not np.any(peers):
            if allow_missing:
                continue
            raise ValueError(f'No valid A/SNR at Length={length[index]:g} s to estimate noise for point {index}.')
        sigma[index] = np.median(sigma[peers])
    return sigma, imputed & np.isfinite(sigma)


def noisy_grids(field, sigma, times, on_indices, measurement_indices, layout,
                trials, seed, linear_fit=False, normalize_amplitude=False, method="linear"):
    """Draw independent quadrature noise and apply the same ON calibration and gridding."""
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        noisy = field + sigma * (rng.standard_normal(len(field)) + 1j * rng.standard_normal(len(field)))
        corrected, _, _ = calibrate_phase(noisy, times, on_indices, linear_fit, method=method)
        if normalize_amplitude:
            corrected, _ = calibrate_amplitude(corrected, times, on_indices, method=method)
        yield average_grid(corrected[measurement_indices], layout)


class SliceNoiseStatistics:
    """Streaming sample SD of dB amplitude and circular SD of phase."""

    def __init__(self, shape, db_factor):
        self.db_factor = db_factor
        self.count = 0
        self.mean_db = np.zeros(shape)
        self.sum_squared = np.zeros(shape)
        self.phase_sum = np.zeros(shape, dtype=complex)

    def add(self, amplitude, phase):
        # The plot reference is fixed, so its logarithm cancels from the SD.
        amplitude_db = self.db_factor * np.log10(np.maximum(amplitude, np.finfo(float).tiny))
        self.count += 1
        delta = amplitude_db - self.mean_db
        self.mean_db += delta / self.count
        self.sum_squared += delta * (amplitude_db - self.mean_db)
        self.phase_sum += np.exp(1j * phase)

    def errors(self, valid):
        amplitude_std = np.sqrt(np.maximum(self.sum_squared, 0) / (self.count - 1))
        resultant = np.abs(self.phase_sum) / self.count
        phase_std = np.rad2deg(np.sqrt(-2 * np.log(np.clip(resultant, np.finfo(float).tiny, 1))))
        return np.where(valid, amplitude_std, np.nan), np.where(valid, phase_std, np.nan)


def slice_noise_errors(grids, beam_valid, aperture_valid, x, y, fit_mask, db_factor):
    """Propagate the same trials into beam cells and tilt-corrected aperture slices."""
    beam_stats = None if beam_valid is None else SliceNoiseStatistics(beam_valid.shape, db_factor)
    aperture_stats = None if aperture_valid is None else SliceNoiseStatistics(aperture_valid.shape, db_factor)
    for beam, raw in grids:
        if beam_stats is not None:
            beam_stats.add(np.abs(raw), np.angle(raw))
        if aperture_stats is not None:
            aperture = aperture_from_beam(beam)
            phase, _, _ = remove_phase_tilt(correct_aperture_phase(aperture), x, y, fit_mask)
            aperture_stats.add(np.abs(aperture), phase)
    return (None if beam_stats is None else beam_stats.errors(beam_valid),
            None if aperture_stats is None else aperture_stats.errors(aperture_valid))


def _load_accelerator():
    """Build once per source version, outside the checkout. Return None on unsupported hosts."""
    import ctypes as ct
    import hashlib
    from pathlib import Path
    import subprocess
    import sys
    import tempfile

    if sys.platform != "linux":
        return None
    source = Path(__file__).with_suffix(".cpp")
    try:
        key = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        cache = Path.home() / ".cache" / "radio_holography"
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = cache / f"mc-{os.uname().machine}-{key}.so"
        if not target.exists():
            # Publish atomically when several observations start together.
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                binary = Path(tmp) / "mc.so"
                subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
                                str(source), "-o", str(binary), "-l:libfftw3.so.3"],
                               capture_output=True, check=True)
                os.replace(binary, target)
        evaluate = ct.CDLL(str(target)).aperture_batch
    except (OSError, subprocess.CalledProcessError, AttributeError, RuntimeError) as exc:
        reason = exc.stderr.decode(errors="replace")[-400:] if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(f"[MC] C++ unavailable, using NumPy ({reason.strip()})")
        return None

    real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    complex_array = np.ctypeslib.ndpointer(np.complex128, flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    evaluate.argtypes = [ct.c_int] * 4 + [ct.c_int64] * 3 + [
        complex_array, real, real, real, real, index, index, real, index, index, index, index, complex_array]
    evaluate.restype = ct.c_int
    return evaluate


def _linear_setup(field, sigma, times, on, samples, layout):
    """Validate the indices and prepare common interpolation and FFT mappings."""
    field = np.ascontiguousarray(field, dtype=np.complex128)
    sigma = np.ascontiguousarray(sigma, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    on = np.asarray(on)
    samples = np.ascontiguousarray(samples, dtype=np.int64)
    cell, count, nearest = (np.ascontiguousarray(v, dtype=np.int64) for v in layout)
    # Check every array indexed by the native loop before passing pointers.
    if (field.ndim != 1 or sigma.shape != field.shape or np.shape(times) != field.shape
            or on.ndim != 1 or on.size < 2 or np.any((on < 0) | (on >= field.size))
            or samples.ndim != 1 or cell.shape != samples.shape or count.ndim != 2
            or nearest.shape != count.shape or np.any((samples < 0) | (samples >= field.size))
            or np.any((cell < 0) | (cell >= count.size))
            or np.any((nearest < 0) | (nearest >= count.size)) or np.any(count.ravel()[nearest] <= 0)):
        raise ValueError("Invalid Monte Carlo measurement or grid layout")

    nodes = times[on]
    if not np.all(np.diff(nodes) > 0):
        raise ValueError("ON epochs must be strictly increasing")
    query = times[samples]
    left = np.searchsorted(nodes, query, side="right") - 1
    left = np.ascontiguousarray(np.clip(left, 0, len(nodes) - 2), dtype=np.int64)
    weight = np.clip((query - nodes[left]) / (nodes[left + 1] - nodes[left]), 0., 1.)
    weight = np.ascontiguousarray(weight, dtype=np.float64)
    fill = np.fft.ifftshift(nearest)
    shift = np.fft.fftshift(np.arange(count.size, dtype=np.int64).reshape(count.shape))
    return field, sigma, on, samples, cell, count, left, weight, fill, shift


def _linear_draws(field, sigma, on, trials, seed, batch):
    """Use the same PCG64 sequence for every implementation, independent of batch size."""
    rng = np.random.default_rng(seed)
    for start in range(0, trials, batch):
        n = min(trials - start, batch)
        draws = rng.standard_normal((n, 2, field.size))
        anchors = field[on] + sigma[on] * (draws[:, 0, on] + 1j * draws[:, 1, on])
        phase = np.ascontiguousarray(np.unwrap(np.angle(anchors), axis=1))
        amplitude = np.ascontiguousarray(np.abs(anchors * np.exp(-1j * phase)))
        if not np.all(np.isfinite(amplitude) & (amplitude > 0)):
            raise ValueError("ON amplitudes must be finite and positive.")
        yield draws, phase, amplitude


def _linear_apertures(field, sigma, times, on, samples, layout, trials, seed, workers):
    """Batch the default ON calibration. Preserve real/imaginary draw order per trial."""
    from scipy import fft

    field, sigma, on, samples, cell, count, left, weight, fill, shift = _linear_setup(
        field, sigma, times, on, samples, layout)
    native = _load_accelerator() if workers > 0 else None
    if native:
        print(f"[MC] C++ / FFTW / OpenMP ({workers} threads)")
    else:
        print("[MC] NumPy / SciPy batch")
    batch = min(48 if native else 12, max(1, 262144 // max(field.size, count.size)))
    for draws, phase, amplitude in _linear_draws(field, sigma, on, trials, seed, batch):
        n = len(draws)
        if native:
            aperture = np.empty((n,) + count.shape, dtype=np.complex128)
            status = native(min(workers, n), n, *count.shape, field.size, samples.size, len(on),
                            field, sigma, draws, phase, amplitude, samples, left, weight,
                            cell, count, fill, shift, aperture)
            if status == 0:
                yield aperture
                continue
            print("[MC] FFTW initialization failed, continuing with NumPy using the same draws")
            native = None

        def interpolate(values):
            return (1 - weight) * values[:, left] + weight * values[:, left + 1]

        noisy = field + sigma * (draws[:, 0] + 1j * draws[:, 1])
        corrected = noisy[:, samples] * np.exp(-1j * interpolate(phase)) / interpolate(amplitude)
        grid = np.zeros((n, count.size), dtype=complex)
        np.add.at(grid, (slice(None), cell), corrected)
        beam = grid[:, fill] / count.ravel()[fill]
        yield fft.ifft2(beam).reshape(n, -1)[:, shift]


def _map_percentiles(values, workers):
    """Reduce independent pixel blocks, preserving exact NumPy linear quantiles."""
    if workers <= 1:
        return np.percentile(values, [16, 84], axis=0)

    def reduce_block(block):
        # Private contiguous trial vectors keep the saved trial order intact.
        vectors = np.moveaxis(block, 0, -1).copy(order="C")
        return np.percentile(vectors, [16, 84], axis=-1, overwrite_input=True)

    chunks = np.array_split(values, min(2 * workers, values.shape[1]), axis=1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(reduce_block, chunks)), axis=1)


def run_monte_carlo(field, sigma, times, on_indices, measurement_indices, layout,
                    x, y, fit_mask, rms_masks, wavelength, trials, seed=None,
                    linear_fit=False, progress=None, normalize_amplitude=False, method="linear",
                    backend="auto"):
    """Propagate independent complex noise on original points including ONs.

    Geometry, peak shift, gridding assignment, ON membership and RMS masks are
    fixed at their nominal values. Every trial refits the ON phase and tilt.
    """
    if backend not in ("auto", "numpy", "cpp", "fortran", "rust"):
        raise ValueError("Unknown Monte Carlo backend")
    fused = backend not in ("auto", "numpy")
    shape = layout[1].shape
    amplitudes = np.empty((trials,) + shape)
    phase_deltas = np.empty_like(amplitudes)
    surfaces = np.empty_like(amplitudes)
    metrics = np.empty((trials, len(rms_masks)))
    factor = wavelength * 1000 / (4 * np.pi)
    nominal, _, _ = calibrate_phase(field, times, on_indices, linear_fit, method=method)
    if normalize_amplitude:
        nominal, _ = calibrate_amplitude(nominal, times, on_indices, method=method)
    nominal_grid, _ = average_grid(nominal[measurement_indices], layout)
    nominal_aperture = aperture_from_beam(nominal_grid)
    nominal_phase = np.angle(nominal_aperture)
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    # On the 81 x 81 raster, extra threads pay off for longer runs.
    default_workers = 8 if trials >= 1000 else 4
    workers = int(os.getenv("HOLOGRAPHY_MC_WORKERS", str(default_workers)))
    if workers < 0:
        raise ValueError("HOLOGRAPHY_MC_WORKERS must be nonnegative")
    workers = min(workers, available, trials)
    linear = (normalize_amplitude and not linear_fit and method == "linear"
            and np.asarray(on_indices).dtype.kind in "iu"
            and np.asarray(measurement_indices).dtype.kind in "iu"
            and np.shape(sigma) == np.shape(field))
    if fused and (not linear or not workers or trials < 2):
        raise ValueError("Native MC needs linear ON interpolation, amplitude normalization, "
                         "index vectors, positive workers and at least two trials")
    # Fixed geometry permits a single least-squares pseudoinverse for all trials.
    design = np.column_stack((x[fit_mask], y[fit_mask], np.ones(np.count_nonzero(fit_mask))))
    inverse = np.linalg.pinv(design, rcond=np.finfo(float).eps * max(design.shape))
    if fused:
        from mc_native import propagate
        setup = _linear_setup(field, sigma, times, on_indices, measurement_indices, layout)
        unit_sum, branch_count = propagate(
            backend, setup, _linear_draws, workers, seed, progress, x, y, fit_mask, inverse,
            rms_masks, nominal_phase, factor, amplitudes, phase_deltas, surfaces, metrics)
        return _summarize(amplitudes, phase_deltas, surfaces, metrics, unit_sum, branch_count,
                          nominal_aperture, workers)

    if linear:
        batches = _linear_apertures(field, sigma, times, on_indices, measurement_indices,
                                    layout, trials, seed, 0 if backend == "numpy" else workers)
    else:
        grids = noisy_grids(field, sigma, times, on_indices, measurement_indices, layout,
                            trials, seed, linear_fit, normalize_amplitude, method)
        batches = (aperture_from_beam(beam)[None, ...] for beam, _ in grids)
    threshold = np.deg2rad(135)
    nominal_branch = np.abs(nominal_phase) > threshold
    branch_count = np.zeros(shape, dtype=int)
    unit_sum = np.zeros(shape, dtype=complex)
    start = 0
    for aperture in batches:
        stop = start + len(aperture)
        part = slice(start, stop)
        amp = amplitudes[part]
        np.abs(aperture, out=amp)
        # Unit phasor for circular statistics, including angle(0) = 0.
        unit = np.divide(aperture, amp, out=np.ones_like(aperture), where=amp != 0)
        unit_sum += unit.sum(axis=0)
        raw = np.angle(aperture)
        branch_count += np.count_nonzero((np.abs(raw) > threshold) != nominal_branch, axis=0)
        delta = phase_deltas[part]
        np.subtract(raw, nominal_phase, out=delta)
        delta[delta > np.pi] -= 2 * np.pi
        delta[delta < -np.pi] += 2 * np.pi

        _fold_phase(raw)
        a, b, c = inverse @ raw[:, fit_mask].T
        plane = a[:, None, None] * x + b[:, None, None] * y + c[:, None, None]
        surfaces[part] = (raw - plane) * factor
        for column, mask in enumerate(rms_masks):
            metrics[part, column] = np.sqrt(np.mean(surfaces[part, mask] ** 2, axis=1))
        if progress is not None:
            for done in range(start + 1, stop + 1):
                progress(done, trials)
        start = stop
    return _summarize(amplitudes, phase_deltas, surfaces, metrics, unit_sum, branch_count,
                      nominal_aperture, workers)


def _summarize(amplitudes, phase_deltas, surfaces, metrics, unit_sum, branch_count,
               nominal_aperture, workers):
    trials = len(amplitudes)
    mean_unit = unit_sum / trials
    circular_mean = np.angle(mean_unit)
    resultant = np.abs(mean_unit)
    circular_std = np.sqrt(-2 * np.log(np.clip(resultant, np.finfo(float).tiny, 1)))
    phase_lo, phase_hi = _map_percentiles(phase_deltas, workers)
    surface_lo, surface_hi = _map_percentiles(surfaces, workers)
    return dict(amplitude_mean=amplitudes.mean(axis=0),
                amplitude_std=amplitudes.std(axis=0, ddof=1),
                raw_phase_mean_rad=circular_mean, raw_phase_circular_std_rad=circular_std,
                raw_phase_delta_p16_rad=phase_lo,
                raw_phase_delta_p84_rad=phase_hi,
                surface_mean_mm=surfaces.mean(axis=0), surface_std_mm=surfaces.std(axis=0, ddof=1),
                surface_p16_mm=surface_lo,
                surface_p84_mm=surface_hi,
                surface_trials_mm=surfaces, rms_trials_mm=metrics,
                phase_branch_change_fraction=branch_count / trials,
                nominal_aperture=nominal_aperture)


