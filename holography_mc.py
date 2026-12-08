"""Shared numerical steps and thermal-noise Monte Carlo for Holography.py."""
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
    phase = np.angle(field)
    phase = np.where(phase > np.deg2rad(135), phase - np.pi, phase)
    return np.where(phase < -np.deg2rad(135), phase + np.pi, phase)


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


def noise_sigmas(amplitude, snr, length, snr_definition="quadrature", *, allow_missing=False):
    """Estimate per-quadrature SD, filling invalid estimates from equal exposures."""
    if snr_definition not in ("quadrature", "mean-amplitude"):
        raise ValueError(f"Unknown SNR definition: {snr_definition}")
    amplitude, length = np.asarray(amplitude, dtype=float), np.asarray(length, dtype=float)
    if not np.all(np.isfinite(amplitude) & (amplitude >= 0) & np.isfinite(length) & (length > 0)):
        raise ValueError('Monte Carlo requires finite nonnegative Amp and positive Length.')
    sigma = quadrature_sigma(amplitude, snr, snr_definition)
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


def run_monte_carlo(field, sigma, times, on_indices, measurement_indices, layout,
                    x, y, fit_mask, rms_masks, wavelength, trials, seed=None,
                    linear_fit=False, progress=None, normalize_amplitude=False, method="linear"):
    """Propagate independent complex noise on original points including ONs.

    Geometry, peak shift, gridding assignment, ON membership and RMS masks are
    fixed at their nominal values. Every trial refits the ON phase and tilt.
    """
    shape = layout[1].shape
    amplitudes = np.empty((trials,) + shape)
    raw_phases = np.empty_like(amplitudes)
    surfaces = np.empty_like(amplitudes)
    metrics = np.empty((trials, len(rms_masks)))
    factor = wavelength * 1000 / (4 * np.pi)
    nominal, _, _ = calibrate_phase(field, times, on_indices, linear_fit, method=method)
    if normalize_amplitude:
        nominal, _ = calibrate_amplitude(nominal, times, on_indices, method=method)
    nominal_grid, _ = average_grid(nominal[measurement_indices], layout)
    nominal_aperture = aperture_from_beam(nominal_grid)
    nominal_phase = np.angle(nominal_aperture)
    nominal_branch = np.abs(nominal_phase) > np.deg2rad(135)
    branch_count = np.zeros(shape, dtype=int)
    grids = noisy_grids(field, sigma, times, on_indices, measurement_indices, layout,
                        trials, seed, linear_fit, normalize_amplitude, method)
    for trial, (beam, _) in enumerate(grids):
        aperture = aperture_from_beam(beam)
        amplitudes[trial] = np.abs(aperture)
        raw_phases[trial] = np.angle(aperture)
        branch_count += ((np.abs(raw_phases[trial]) > np.deg2rad(135)) != nominal_branch)
        phase, _, _ = remove_phase_tilt(correct_aperture_phase(aperture), x, y, fit_mask)
        surfaces[trial] = phase * factor
        for column, mask in enumerate(rms_masks):
            metrics[trial, column] = np.sqrt(np.mean(surfaces[trial][mask] ** 2))
        if progress is not None:
            progress(trial + 1, trials)
    # Wrapped differences avoid artificial 360 degree jumps in raw phase.
    residual_phase = np.angle(np.exp(1j * (raw_phases - nominal_phase)))
    circular_mean = np.angle(np.mean(np.exp(1j * raw_phases), axis=0))
    resultant = np.abs(np.mean(np.exp(1j * raw_phases), axis=0))
    circular_std = np.sqrt(-2 * np.log(np.clip(resultant, np.finfo(float).tiny, 1)))
    return dict(amplitude_mean=amplitudes.mean(axis=0),
                amplitude_std=amplitudes.std(axis=0, ddof=1),
                raw_phase_mean_rad=circular_mean, raw_phase_circular_std_rad=circular_std,
                raw_phase_delta_p16_rad=np.percentile(residual_phase, 16, axis=0),
                raw_phase_delta_p84_rad=np.percentile(residual_phase, 84, axis=0),
                surface_mean_mm=surfaces.mean(axis=0), surface_std_mm=surfaces.std(axis=0, ddof=1),
                surface_p16_mm=np.percentile(surfaces, 16, axis=0),
                surface_p84_mm=np.percentile(surfaces, 84, axis=0),
                surface_trials_mm=surfaces, rms_trials_mm=metrics,
                phase_branch_change_fraction=branch_count / trials,
                nominal_aperture=nominal_aperture)


