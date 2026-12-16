"""Diagnostic analyses of the calibrated complex raster and aperture."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from holography_mc import (
    average_grid,
    grid_layout,
    aperture_from_beam,
    correct_aperture_phase,
    remove_phase_tilt,
    calibrate_phase,
    calibrate_amplitude,
)

ARCMIN = np.pi / 10800


def rms(values, mask, weight=None):
    values = np.asarray(values)[mask]
    if not len(values):
        return np.nan
    if weight is None:
        return float(np.sqrt(np.mean(values**2)))
    weights = np.asarray(weight)[mask]
    return float(np.sqrt(np.average(values**2, weights=weights))) if weights.sum() > 0 else np.nan


def aperture_result(beam, az, el, wavelength, diameter, center_block, fit_max=None):
    """Reconstruct on the actual angular sampling grid, including anisotropic grids."""
    if len(az) < 2 or len(el) < 2:
        raise ValueError("two or more samples are needed in both grid directions")
    da, de = np.diff(az).mean() * ARCMIN, np.diff(el).mean() * ARCMIN
    dx, dy = wavelength / (len(az) * da), wavelength / (len(el) * de)
    if min(wavelength / da, wavelength / de) < diameter:
        raise ValueError("aperture sampling period is shorter than the reflector diameter")
    x = (np.arange(len(az)) - len(az) // 2) * dx
    y = (np.arange(len(el)) - len(el) // 2) * dy
    X, Y = np.meshgrid(x, y)
    radius = np.hypot(X, Y)
    aperture = aperture_from_beam(beam)
    phase = correct_aperture_phase(aperture)
    fit_max = diameter / 2 - 2 if fit_max is None else fit_max
    fit_mask = (radius >= 2) & (radius <= fit_max) & (radius < diameter / 2)
    if fit_mask.sum() < 10:
        raise ValueError("too few aperture pixels for tilt fitting")
    phase_tilt, _, coeff = remove_phase_tilt(phase, X, Y, fit_mask)
    surface = phase_tilt * wavelength * 1000 / (4 * np.pi)
    mask = np.hypot(np.abs(X) + dx / 2, np.abs(Y) + dy / 2) < diameter / 2
    mask &= ~((np.abs(X) <= center_block / 2) & (np.abs(Y) <= center_block / 2))
    mask &= np.isfinite(surface)
    annulus = mask & (radius >= 2) & (radius <= 12)
    return dict(
        aperture=aperture,
        phase=phase_tilt,
        phase_before=phase,
        surface=surface,
        coeff=coeff,
        x=x,
        y=y,
        X=X,
        Y=Y,
        radius=radius,
        dx=dx,
        dy=dy,
        period_x=wavelength / da,
        period_y=wavelength / de,
        mask=mask,
        annulus=annulus,
    )


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def row_directions(df, indices, scan_axis, az, el):
    """Classify fixed-coordinate legs using rate metadata or time-ordered positions."""
    primary = az if scan_axis == "az" else el
    cross = el if scan_axis == "az" else az
    selected = df.iloc[indices]
    main_rate = ("Az" if scan_axis == "az" else "El") + "_Rate_arcmin_s"
    cross_rate = ("El" if scan_axis == "az" else "Az") + "_Rate_arcmin_s"
    usable = np.ones(len(indices), dtype=bool)
    if main_rate in selected and cross_rate in selected:
        pr = selected[main_rate].to_numpy(float)
        cr = selected[cross_rate].to_numpy(float)
        usable = np.isfinite(pr) & np.isfinite(cr) & (np.abs(pr) > 1e-5) & (np.abs(cr) < 0.2)
    direction = np.zeros(len(indices), dtype=int)
    rounded = np.round(cross, 6)
    for level in np.unique(rounded):
        mask = (rounded == level) & usable
        if mask.sum() < 2:
            continue
        if main_rate in selected and cross_rate in selected:
            signs = np.sign(pr[mask])
            if len(np.unique(signs)) != 1:
                continue
            sign = signs[0]
        else:
            delta = np.diff(primary[mask])
            delta = delta[np.abs(delta) > 1e-5]
            if not len(delta) or np.any(np.sign(delta) != np.sign(delta[0])):
                continue
            sign = np.sign(delta[0])
        direction[mask] = int(sign)
    return direction


def interpolate_surface(result, x, y):
    Y, X = np.meshgrid(y, x, indexing="ij")
    points = np.stack([Y, X], axis=-1)
    interp = RegularGridInterpolator(
        (result["y"], result["x"]), result["surface"], bounds_error=False, fill_value=np.nan
    )
    valid = (
        RegularGridInterpolator(
            (result["y"], result["x"]), result["mask"].astype(float), bounds_error=False, fill_value=0
        )(points)
        >= 1 - 1e-10
    )
    return interp(points), valid


def comparison_row(name, result, nominal_rms):
    value = rms(result["surface"], result["mask"])
    return dict(
        case=name,
        full_rms_mm=value,
        annulus_rms_mm=rms(result["surface"], result["annulus"]),
        delta_mm=value - nominal_rms,
        delta_percent=100 * (value / nominal_rms - 1) if nominal_rms > 0 else np.nan,
        aperture_dx_m=result["dx"],
        aperture_dy_m=result["dy"],
        period_x_m=result["period_x"],
        period_y_m=result["period_y"],
        pixels=int(result["mask"].sum()),
    )


def direction_comparison(
    folder,
    df,
    indices,
    az,
    el,
    corrected,
    stationary,
    scan_axis,
    axes,
    wavelength,
    diameter,
    center_block,
    nominal,
    mc=None,
):
    keep = ~stationary[indices]
    direction = np.zeros(len(indices), dtype=int)
    direction[keep] = row_directions(df, indices[keep], scan_axis, az[keep], el[keep])
    cross = el if scan_axis == "az" else az
    az_axis, el_axis = axes
    step = np.diff(el_axis if scan_axis == "az" else az_axis).mean()
    results = {"all": nominal}
    layouts = {}
    for name, sign in [("increasing", 1), ("decreasing", -1)]:
        mask = direction == sign
        levels = np.unique(np.round(cross[mask], 6))
        if len(levels) < 2:
            raise ValueError(f"{name}: no sufficient unambiguous raster rows")
        # Preserve the true interlaced spacing; filling odd/even rows on the full lattice is invalid.
        spacing = 2 * step
        position = (levels - levels[0]) / spacing
        if not np.allclose(position, np.rint(position), atol=1e-4):
            raise ValueError(f"{name}: cross-row spacing is not an interlaced raster")
        axis = levels[0] + np.arange(round(position[-1]) + 1) * spacing
        a, e = (az_axis, axis) if scan_axis == "az" else (axis, el_axis)
        layout = grid_layout(az[mask], el[mask], a, e)
        beam, _ = average_grid(corrected[indices[mask]], layout)
        results[name] = aperture_result(beam, a, e, wavelength, diameter, center_block)
        layouts[name] = (mask, layout, a, e)
    # A leg-only full reconstruction gives a like-for-like comparison when the
    # normal map contains extra turnaround or stationary calibration samples.
    leg = direction != 0
    layout = grid_layout(az[leg], el[leg], az_axis, el_axis)
    beam, _ = average_grid(corrected[indices[leg]], layout)
    results["all_legs"] = aperture_result(beam, az_axis, el_axis, wavelength, diameter, center_block)
    layouts["all_legs"] = (leg, layout, az_axis, el_axis)
    nominal_rms = rms(nominal["surface"], nominal["mask"])
    rows = [comparison_row(name, result, nominal_rms) for name, result in results.items()]
    grids = {
        name: interpolate_surface(result, nominal["x"], nominal["y"]) for name, result in results.items()
    }
    common = nominal["mask"].copy()
    for _, valid in grids.values():
        common &= valid
    if not common.any():
        raise ValueError("no common aperture pixels for direction comparison")
    for row in rows:
        row["common_rms_mm"] = rms(grids[row["case"]][0], common)
        row["common_pixels"] = int(common.sum())
    difference = grids["increasing"][0] - grids["decreasing"][0]
    diff_rms = rms(difference, common)
    pd.DataFrame(rows).to_csv(folder / "direction_rms.csv", index=False)
    pd.DataFrame(
        [
            dict(
                difference_rms_mm=diff_rms,
                common_pixels=int(common.sum()),
                increasing_samples=int((direction == 1).sum()),
                decreasing_samples=int((direction == -1).sum()),
                excluded_samples=int((direction == 0).sum()),
            )
        ]
    ).to_csv(folder / "direction_difference.csv", index=False)
    np.savez_compressed(
        folder / "direction_maps.npz",
        x_m=nominal["x"],
        y_m=nominal["y"],
        common_mask=common,
        difference_mm=np.where(common, difference, np.nan),
        **{name + "_surface_mm": np.where(common, grid[0], np.nan) for name, grid in grids.items()},
    )
    fig, axs = plt.subplots(3, 3, figsize=(14, 12))
    shown = ("all", "increasing", "decreasing")
    bound = max(np.nanmax(np.abs(results[k]["surface"][results[k]["mask"]])) for k in shown)
    bound = max(bound, 1e-9)
    display_radius = min(diameter / 2 + 2, *(min(r["period_x"], r["period_y"]) / 2 for r in results.values()))
    for col, name in enumerate(shown):
        r = results[name]
        extent = [
            r["x"][0] - r["dx"] / 2,
            r["x"][-1] + r["dx"] / 2,
            r["y"][0] - r["dy"] / 2,
            r["y"][-1] + r["dy"] / 2,
        ]
        for row, values, cmap, limits, label in [
            (0, np.abs(r["aperture"]) / np.abs(r["aperture"]).max(), "viridis", (0, 1), "Amplitude"),
            (1, np.rad2deg(r["phase"]), "twilight", (-180, 180), "Phase [deg]"),
            (2, np.where(r["mask"], r["surface"], np.nan), "coolwarm", (-bound, bound), "Surface [mm]"),
        ]:
            im = axs[row, col].imshow(
                values,
                extent=extent,
                origin="lower",
                aspect="equal",
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
            )
            fig.colorbar(im, ax=axs[row, col], label=label)
            axs[row, col].set(
                xlabel="X [m]",
                ylabel="Y [m]",
                title=name,
                xlim=(-display_radius, display_radius),
                ylim=(-display_radius, display_radius),
            )
    save_figure(fig, folder / "direction_comparison.png")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.pcolormesh(
        nominal["x"], nominal["y"], np.where(common, difference, np.nan), shading="auto", cmap="coolwarm"
    )
    fig.colorbar(im, ax=ax, label="Increasing - decreasing [mm]")
    ax.set(xlabel="X [m]", ylabel="Y [m]", aspect="equal", title=f"Difference RMS = {diff_rms:.3f} mm")
    save_figure(fig, folder / "direction_difference.png")
    if mc is not None:
        field, times, on_idx, linear_fit, method, sigma, trials, seed = mc
        rng = np.random.default_rng(seed)
        records = []
        for trial in range(trials):
            noisy = field + sigma * (rng.standard_normal(len(field)) + 1j * rng.standard_normal(len(field)))
            cal, _, _ = calibrate_phase(noisy, times, on_idx, linear_fit, method=method)
            cal, _ = calibrate_amplitude(cal, times, on_idx, method=method)
            trial_grids = {}
            record = {"trial": trial + 1}
            for name, (mask, layout, a, e) in layouts.items():
                beam, _ = average_grid(cal[indices[mask]], layout)
                r = aperture_result(beam, a, e, wavelength, diameter, center_block)
                trial_grids[name] = interpolate_surface(r, nominal["x"], nominal["y"])[0]
                record[name + "_common_rms_mm"] = rms(trial_grids[name], common)
            record["difference_rms_mm"] = rms(trial_grids["increasing"] - trial_grids["decreasing"], common)
            records.append(record)
        data = pd.DataFrame(records)
        data.to_csv(folder / "direction_mc_trials.csv", index=False)
        data.drop(columns="trial").agg(["mean", "std"]).T.to_csv(folder / "direction_mc_summary.csv")


def on_diagnostics(
    folder,
    df,
    field,
    times,
    selected,
    stationary,
    indices,
    layout,
    axes,
    wavelength,
    diameter,
    block,
    nominal,
    nominal_on_count,
):
    on = selected[stationary[selected]]
    if len(on) < 3:
        raise ValueError("at least three adopted stationary ON points are needed")
    nominal_rms = rms(nominal["surface"], nominal["mask"])
    records = []
    comparisons = []
    methods = ("linear", "cubic", "pchip")
    for method in methods:
        for k, index in enumerate(on):
            subset = np.delete(on, k)
            try:
                _, phase, _ = calibrate_phase(field, times, subset, method=method)
                _, amp = calibrate_amplitude(field, times, subset, method=method)
                records.append(
                    dict(
                        method=method,
                        epoch=df.iloc[index].Epoch,
                        endpoint=k == 0 or k == len(on) - 1,
                        measured_amplitude=abs(field[index]),
                        predicted_amplitude=amp[index],
                        amplitude_residual_percent=100 * (abs(field[index]) / amp[index] - 1),
                        measured_phase_deg=np.angle(field[index], deg=True),
                        predicted_phase_deg=np.angle(np.exp(1j * phase[index]), deg=True),
                        phase_residual_deg=np.angle(field[index] * np.exp(-1j * phase[index]), deg=True),
                    )
                )
            except ValueError:
                records.append(
                    dict(
                        method=method,
                        epoch=df.iloc[index].Epoch,
                        endpoint=k == 0 or k == len(on) - 1,
                        amplitude_residual_percent=np.nan,
                        phase_residual_deg=np.nan,
                    )
                )
        try:
            cal, _, _ = calibrate_phase(field, times, on, method=method)
            cal, _ = calibrate_amplitude(cal, times, on, method=method)
            beam, _ = average_grid(cal[indices], layout)
            result = aperture_result(beam, *axes, wavelength, diameter, block)
            comparisons.append(
                dict(
                    case=method + "_stationary",
                    on_count=len(on),
                    **{k: v for k, v in comparison_row("", result, nominal_rms).items() if k != "case"},
                )
            )
        except ValueError as exc:
            comparisons.append(dict(case=method + "_stationary", on_count=len(on), error=str(exc)))
    for parity in (0, 1):
        subset = on[parity::2]
        try:
            cal, _, _ = calibrate_phase(field, times, subset)
            cal, _ = calibrate_amplitude(cal, times, subset)
            beam, _ = average_grid(cal[indices], layout)
            result = aperture_result(beam, *axes, wavelength, diameter, block)
            comparisons.append(
                dict(
                    case=f"linear_stride2_{parity}",
                    on_count=len(subset),
                    **{k: v for k, v in comparison_row("", result, nominal_rms).items() if k != "case"},
                )
            )
        except ValueError as exc:
            comparisons.append(dict(case=f"linear_stride2_{parity}", on_count=len(subset), error=str(exc)))
    data = pd.DataFrame(records)
    data.to_csv(folder / "on_loo.csv", index=False)
    compare = pd.DataFrame(
        [
            dict(
                case="nominal",
                on_count=nominal_on_count,
                full_rms_mm=nominal_rms,
                annulus_rms_mm=rms(nominal["surface"], nominal["annulus"]),
                delta_mm=0,
                delta_percent=0,
            ),
            *comparisons,
        ]
    )
    compare.to_csv(folder / "on_calibration_comparison.csv", index=False)
    stats = []
    for method, group in data.groupby("method"):
        interior = group[~group.endpoint]
        stats.append(
            dict(
                method=method,
                interior_count=len(interior),
                valid_count=int(interior.amplitude_residual_percent.notna().sum()),
                amplitude_rms_percent=np.sqrt(np.mean(interior.amplitude_residual_percent**2)),
                phase_rms_deg=np.sqrt(np.mean(interior.phase_residual_deg**2)),
            )
        )
    pd.DataFrame(stats).to_csv(folder / "on_loo_summary.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for method, g in data.groupby("method"):
        g = g[~g.endpoint]
        axs[0].plot(g.epoch, g.amplitude_residual_percent, "o-", label=method)
        axs[1].plot(g.epoch, g.phase_residual_deg, "o-", label=method)
    for ax, label in zip(axs, ["Amplitude residual [%]", "Phase residual [deg]"]):
        ax.axhline(0, color="k", lw=0.7)
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    save_figure(fig, folder / "on_loo.png")
    if "predicted_amplitude" in data and "predicted_phase_deg" in data:
        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        for method, g in data.groupby("method"):
            axs[0].plot(g.epoch, g.predicted_amplitude, "o-", label=method)
            axs[1].plot(g.epoch, g.predicted_phase_deg, "o-", label=method)
        measured = data[data.method == "linear"]
        axs[0].plot(measured.epoch, measured.measured_amplitude, "k.", label="Measured")
        axs[1].plot(measured.epoch, measured.measured_phase_deg, "k.", label="Measured")
        for ax, label in zip(axs, ("Amplitude", "Wrapped phase [deg]")):
            ax.set_ylabel(label)
            ax.legend()
            ax.grid(alpha=0.25)
        fig.autofmt_xdate()
        save_figure(fig, folder / "on_loo_prediction.png")


def row_diagnostics(
    folder, raw, occupied, axes, scan_axis, wavelength, df, indices, az_data, el_data, stationary
):
    az, el = axes
    step = np.diff(el if scan_axis == "az" else az).mean()
    values = raw if scan_axis == "az" else raw.T
    use = occupied if scan_axis == "az" else occupied.T
    levels = el if scan_axis == "az" else az
    peak = np.abs(values[use]).max()
    rows = []
    cross = el_data if scan_axis == "az" else az_data
    keep = ~stationary[indices]
    direction = np.zeros(len(indices), dtype=int)
    direction[keep] = row_directions(df, indices[keep], scan_axis, az_data[keep], el_data[keep])
    epochs = df["Epoch"].to_numpy(dtype="datetime64[ns]")
    on_times = epochs[stationary]
    sample_times = epochs[indices]
    for_row = np.abs(cross[:, None] - levels).argmin(axis=1)
    snr_values = df["SNR"].to_numpy()[indices]
    for i in range(len(levels)):
        gain = np.nan + 1j * np.nan
        count = 0
        if 0 < i < len(levels) - 1:
            pred = (values[i - 1] + values[i + 1]) / 2
            mask = use[i - 1] & use[i] & use[i + 1] & (np.abs(pred) > 0.05 * peak)
            count = int(mask.sum())
            if count and np.sum(np.abs(pred[mask]) ** 2) > 0:
                gain = np.vdot(pred[mask], values[i, mask]) / np.vdot(pred[mask], pred[mask])
        row_mask = (for_row == i) & ~stationary[indices]
        elapsed = np.nan
        median_snr = np.nan
        scan_direction = 0
        epoch = pd.NaT
        if row_mask.any():
            epoch = sample_times[row_mask][0]
            previous = on_times[on_times <= epoch]
            if len(previous):
                elapsed = (epoch - previous[-1]) / np.timedelta64(1, "s")
            median_snr = np.median(snr_values[row_mask])
            scan_direction = int(np.sign(np.median(direction[row_mask])))
        rows.append(
            dict(
                row=i,
                cross_arcmin=levels[i],
                epoch=epoch,
                seconds_since_on=elapsed,
                direction=scan_direction,
                median_snr=median_snr,
                n_used=count,
                amplitude_residual_percent=(abs(gain) - 1) * 100,
                phase_residual_deg=np.angle(gain, deg=True),
            )
        )
    data = pd.DataFrame(rows)
    data.to_csv(folder / "row_residuals.csv", index=False)
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    spec = []
    for j, col in enumerate(("amplitude_residual_percent", "phase_residual_deg")):
        yy = data[col].to_numpy()
        valid = np.isfinite(yy)
        axs[j, 0].plot(levels, yy, "o-")
        axs[j, 0].set(xlabel=("El" if scan_axis == "az" else "Az") + " [arcmin]", ylabel=col)
        if valid.sum() < 3:
            continue
        ii = np.arange(len(yy))[valid]
        yy = yy[valid]
        yy = yy - np.polyval(np.polyfit(ii, yy, 1), ii)
        frequencies = np.unique(np.r_[np.fft.rfftfreq(len(levels))[1:], 1 / 6, 1 / 2])
        amps = np.abs(np.exp(-2j * np.pi * frequencies[:, None] * ii) @ yy) / len(ii)
        distances = wavelength / (step * ARCMIN) * frequencies
        axs[j, 1].plot(distances, amps)
        axs[j, 1].set(xlabel="Aperture displacement [m]", ylabel="Spectral amplitude")
        for f, a, d in zip(frequencies, amps, distances):
            spec.append(
                dict(
                    quantity=col,
                    cycles_per_row=f,
                    period_rows=1 / f,
                    aperture_displacement_m=d,
                    amplitude=a,
                    n_rows=int(valid.sum()),
                )
            )
    pd.DataFrame(
        spec,
        columns=[
            "quantity",
            "cycles_per_row",
            "period_rows",
            "aperture_displacement_m",
            "amplitude",
            "n_rows",
        ],
    ).to_csv(folder / "row_spectrum.csv", index=False)
    save_figure(fig, folder / "row_diagnostics.png")


def rms_sensitivity(folder, nominal, axes, wavelength, diameter, block, samples, support_mask_path=None):
    n = nominal
    base = rms(n["surface"], n["mask"])
    records = []
    amp = np.abs(n["aperture"])
    amp_rel = amp / amp[n["radius"] < diameter / 2].max()

    def add(kind, value, surface, mask, weight=None, geometry=None):
        geometry = n if geometry is None else geometry
        result = rms(surface, mask, weight)
        records.append(
            dict(
                parameter=kind,
                value=value,
                full_rms_mm=result,
                delta_mm=result - base,
                delta_percent=100 * (result / base - 1) if base > 0 else np.nan,
                pixels=int(mask.sum()),
                aperture_dx_m=geometry["dx"],
                aperture_dy_m=geometry["dy"],
            )
        )

    add("baseline", "nominal", n["surface"], n["mask"])
    for radius in sorted(set([10, 12, diameter / 2 - 2])):
        if radius > diameter / 2:
            continue
        mask = (n["radius"] >= 2) & (n["radius"] <= radius) & (n["radius"] < diameter / 2)
        if mask.sum() < 10:
            continue
        phase, _, _ = remove_phase_tilt(n["phase_before"], n["X"], n["Y"], mask)
        add("tilt_fit_radius_m", f"2-{radius:g}", phase * wavelength * 1000 / (4 * np.pi), n["mask"])
    for r in [10, 12, diameter / 2 - 2, diameter / 2]:
        add("rms_outer_radius_m", r, n["surface"], n["mask"] & (n["radius"] <= r))
    for threshold in [0.1, 0.2, 0.3]:
        add("relative_aperture_amplitude_min", threshold, n["surface"], n["mask"] & (amp_rel >= threshold))
    add("rms_weight", "amplitude", n["surface"], n["mask"], amp)
    add("rms_weight", "power", n["surface"], n["mask"], amp**2)
    if support_mask_path:
        support = np.load(support_mask_path, allow_pickle=False)
        if support.shape != n["mask"].shape or support.dtype != bool:
            raise ValueError("support mask must be a boolean .npy array on the nominal aperture grid")
        add("support_mask", "provided", n["surface"], n["mask"] & ~support)
    az, el = axes
    for width in (60, 50, 40):
        a = np.abs(az) <= width + 1e-8
        e = np.abs(el) <= width + 1e-8
        if a.sum() < 2 or e.sum() < 2 or (a.all() and e.all()):
            continue
        az_data, el_data, field = samples
        selected = (np.abs(az_data) <= width + 1e-8) & (np.abs(el_data) <= width + 1e-8)
        if not selected.any():
            continue
        layout = grid_layout(az_data[selected], el_data[selected], az[a], el[e])
        cropped, _ = average_grid(field[selected], layout)
        result = aperture_result(cropped, az[a], el[e], wavelength, diameter, block)
        add("beam_half_width_arcmin", width, result["surface"], result["mask"], geometry=result)
    table = pd.DataFrame(records)
    table.to_csv(folder / "rms_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, max(5, len(table) * 0.35)))
    ax.barh(np.arange(len(table)), table.full_rms_mm)
    ax.set_yticks(np.arange(len(table)), [f"{a}: {b}" for a, b in zip(table.parameter, table.value)])
    ax.axvline(base, color="k", ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("Surface RMS [mm]")
    save_figure(fig, folder / "rms_sensitivity.png")


def tilt_diagnostics(folder, nominal, axes, wavelength, az_offset, el_offset, fit_result):
    """Report the fitted phase plane and its equivalent beam-center displacement.

    The IFFT convention gives a positive phase slope for a positive beam offset.
    Az/El are the angular coordinates used in the input beam grid (arcmin).
    """
    az, el = axes
    ax, ay, piston = nominal["coeff"]
    origin = np.array([az[len(az) // 2], el[len(el) // 2]])
    offset = np.array([az_offset, el_offset])
    residual = np.array([ax, ay]) * wavelength / (2 * np.pi * ARCMIN)
    center = origin + residual
    original_center = center + offset
    total = np.hypot(*original_center)
    record = dict(
        tilt_x_rad_m=ax,
        tilt_y_rad_m=ay,
        piston_rad=piston,
        tilt_x_deg_m=np.rad2deg(ax),
        tilt_y_deg_m=np.rad2deg(ay),
        piston_deg=np.rad2deg(piston),
        wavelength_m=wavelength,
        fft_origin_az_arcmin=origin[0],
        fft_origin_el_arcmin=origin[1],
        tilt_residual_az_arcmin=residual[0],
        tilt_residual_el_arcmin=residual[1],
        tilt_residual_total_arcmin=np.hypot(*residual),
        tilt_center_shifted_az_arcmin=center[0],
        tilt_center_shifted_el_arcmin=center[1],
        applied_az_offset_arcmin=offset[0],
        applied_el_offset_arcmin=offset[1],
        tilt_center_az_arcmin=original_center[0],
        tilt_center_el_arcmin=original_center[1],
        tilt_center_total_arcmin=total,
        tilt_center_az_arcsec=original_center[0] * 60,
        tilt_center_el_arcsec=original_center[1] * 60,
        tilt_center_total_arcsec=total * 60,
    )

    print("\n--- 位相平面フィットと指向ずれの推定 ---")
    print("phi(x,y) = a_x*x + a_y*y + c (x, y: m)")
    print(f"a_x = {ax:+.8e} rad/m ({np.rad2deg(ax):+.6f} deg/m)")
    print(f"a_y = {ay:+.8e} rad/m ({np.rad2deg(ay):+.6f} deg/m)")
    print(f"c   = {piston:+.8e} rad ({np.rad2deg(piston):+.6f} deg)")
    print(f"波長: {wavelength:.8f} m")

    def print_offset(label, values):
        print(f"{label}: Az={values[0]:+.6f}' ({values[0]*60:+.3f} arcsec), "
              f"El={values[1]:+.6f}' ({values[1]*60:+.3f} arcsec), "
              f"合成={np.hypot(*values):.6f}' ({np.hypot(*values)*60:.3f} arcsec)")

    print_offset("位相傾斜に対応するずれ（FFT原点基準）", residual)
    print_offset("FFT原点（移動後の座標）", origin)
    print_offset("ビーム座標補正の戻し量", offset)
    print_offset("ビーム中心の指向ずれ（元の観測座標基準）", original_center)
    print("[INFO] 符号は元のビームマップ上のピーク位置（指向補正量）。Az/Elは入力ビームの座標規約に従います。")
    if fit_result is not None:
        fit_center = np.array(fit_result["parameters"][1:3]) + offset
        difference = original_center - fit_center
        record.update(
            gauss_center_az_arcmin=fit_center[0],
            gauss_center_el_arcmin=fit_center[1],
            difference_az_arcmin=difference[0],
            difference_el_arcmin=difference[1],
        )
        print_offset("ガウスフィットによるビーム中心", fit_center)
        print_offset("位相傾斜推定 − ガウスフィット", difference)
    path = folder / "tilt_pointing.csv"
    pd.DataFrame([record]).to_csv(path, index=False)
    print(f"[INFO] 位相傾斜・指向ずれの推定結果: {path}")


def _noll_basis(X, Y, radius_m):
    """Noll Z1 through Z6, normalized on the unit disk."""
    x, y = X / radius_m, Y / radius_m
    rho_squared = x**2 + y**2
    z5 = np.sqrt(6) * (2 * x * y)
    z6 = np.sqrt(6) * (x**2 - y**2)
    return np.stack((np.ones_like(x), 2 * x, 2 * y,
                     np.sqrt(3) * (2 * rho_squared - 1), z5, z6), axis=-1)


def _fit_modes(design, phase):
    coefficients, _, rank, _ = np.linalg.lstsq(design, phase, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("非点収差を推定するための独立な開口面画素が不足しています。")
    return coefficients


def _fit_aperture_quadratic(phase_rad, X, Y, fit_mask, radius_m):
    """Fit all six Noll modes through radial order two on the same pixels."""
    basis = _noll_basis(X, Y, radius_m)
    used = fit_mask & (np.hypot(X, Y) <= radius_m) & np.isfinite(phase_rad)
    coefficients = _fit_modes(basis[used], phase_rad[used])
    return coefficients, (basis[..., 4], basis[..., 5]), used


def fit_zernike_astigmatism(phase_rad, X, Y, fit_mask, radius_m):
    """Fit Noll Z5/Z6 jointly with the other modes through radial order two."""
    coefficients, (z5, z6), used = _fit_aperture_quadratic(phase_rad, X, Y, fit_mask, radius_m)
    c5, c6 = coefficients[4:]
    return c5, c6, (c5 * z5, c6 * z6), used


def _plot_y_squared(path, X, Y, radius_m, x2_mm, y2_mm, caption):
    inside = np.hypot(X, Y) <= radius_m
    y2_surface = np.where(inside, y2_mm * (Y / radius_m)**2, np.nan)
    limit = abs(y2_mm) or 1.0
    fig, (map_ax, cut_ax) = plt.subplots(1, 2, figsize=(11, 5.3), layout="constrained")
    image = map_ax.pcolormesh(X, Y, y2_surface, shading="nearest", cmap="coolwarm",
                             vmin=-limit, vmax=limit)
    map_ax.add_patch(plt.Circle((0, 0), radius_m, fill=False, color="black", linewidth=0.8))
    map_ax.set(xlim=(-radius_m, radius_m), ylim=(-radius_m, radius_m), aspect="equal",
               xlabel="x [m]", ylabel="y [m]", title=f"$y^2$ component\nRim − center: {y2_mm:+.3f} mm")
    fig.colorbar(image, ax=map_ax, shrink=0.83, label="Surface equivalent [mm]")

    offset = np.linspace(-radius_m, radius_m, 201)
    squared = (offset / radius_m)**2
    cut_ax.plot(offset, y2_mm * squared, color="tab:orange", label="Along y (x = 0)")
    cut_ax.plot(offset, x2_mm * squared, color="tab:blue", linestyle="--", label="Along x (y = 0)")
    cut_ax.set(xlim=(-radius_m, radius_m), xlabel="Offset [m]",
               ylabel="Change from center [mm]", title="Central cuts of quadratic fit")
    cut_ax.grid(alpha=0.25)
    cut_ax.legend()
    fig.suptitle(caption)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def zernike_astigmatism_diagnostics(folder, phase_rad, X, Y, fit_mask, fit_radii_m, diameter,
                                    wavelength, frequency_mhz, elevation_deg, beam_name):
    """Report fitted astigmatism and directional curvature without changing the phase."""
    radius_m = diameter / 2
    coefficients, (z5, z6), used = _fit_aperture_quadratic(phase_rad, X, Y, fit_mask, radius_m)
    c4, c5, c6 = coefficients[3:]
    # The normalized quadratic terms give the fitted change from center to rim.
    x2_rad = 2 * np.sqrt(3) * c4 + np.sqrt(6) * c6
    y2_rad = 2 * np.sqrt(3) * c4 - np.sqrt(6) * c6
    scale_mm = 1000 * wavelength / (4 * np.pi)
    x2_mm, y2_mm = x2_rad * scale_mm, y2_rad * scale_mm
    amplitude_rad = np.hypot(c5, c6)
    angle_deg = (0.5 * np.rad2deg(np.arctan2(c5, c6))) % 180 if amplitude_rad > 0 else None
    fit_inner_m, fit_outer_m = fit_radii_m
    record = dict(beam_file=beam_name, elevation_deg=elevation_deg, antenna_diameter_m=diameter,
                  frequency_mhz=frequency_mhz, fit_inner_radius_m=fit_inner_m,
                  fit_outer_radius_m=fit_outer_m, fit_pixels=np.count_nonzero(used),
                  z5_rad=c5, z6_rad=c6, z5_deg=np.rad2deg(c5), z6_deg=np.rad2deg(c6),
                  z5_equivalent_mm=c5 * scale_mm, z6_equivalent_mm=c6 * scale_mm,
                  astigmatism_disk_rms_rad=amplitude_rad,
                  astigmatism_disk_rms_equivalent_mm=amplitude_rad * scale_mm,
                  positive_axis_deg_from_x=angle_deg,
                  z4_rad=c4, z4_deg=np.rad2deg(c4), z4_equivalent_mm=c4 * scale_mm,
                  x2_rim_minus_center_rad=x2_rad, x2_rim_minus_center_mm=x2_mm,
                  y2_rim_minus_center_rad=y2_rad, y2_rim_minus_center_mm=y2_mm)
    csv_path = folder / "zernike_astigmatism.csv"
    pd.DataFrame([record]).to_csv(csv_path, index=False)

    z5_mm = np.where(used, c5 * z5 * scale_mm, np.nan)
    z6_mm = np.where(used, c6 * z6 * scale_mm, np.nan)
    combined = z5_mm + z6_mm
    panels = (z5_mm, z6_mm, combined)
    limit = max(np.nanmax(np.abs(panel)) for panel in panels) or 1.0
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    titles = (f"Noll Z5 (diagonal)\n{c5 * scale_mm:+.3f} mm",
              f"Noll Z6 (x/y)\n{c6 * scale_mm:+.3f} mm",
              f"Z5 + Z6\nDisk RMS {amplitude_rad * scale_mm:.3f} mm")
    for ax, panel, title in zip(axes, panels, titles):
        image = ax.pcolormesh(X, Y, panel, shading="nearest", cmap="coolwarm", vmin=-limit, vmax=limit)
        ax.add_patch(plt.Circle((0, 0), radius_m, fill=False, color="black", linewidth=0.8))
        ax.set(xlim=(-radius_m, radius_m), ylim=(-radius_m, radius_m), aspect="equal",
               xlabel="x [m]", title=title)
    axes[0].set_ylabel("y [m]")
    fig.colorbar(image, ax=axes, shrink=0.83, label="Surface equivalent [mm]")
    caption = f"{diameter:g} m  •  {frequency_mhz:g} MHz  •  Fit radii {fit_inner_m:g}–{fit_outer_m:g} m"
    if elevation_deg is not None:
        caption += f"  •  Elevation {elevation_deg:g}°"
    fig.suptitle(caption)
    fig.savefig(folder / "zernike_astigmatism.png", dpi=150)
    plt.close(fig)

    _plot_y_squared(folder / "zernike_y_squared.png", X, Y, radius_m, x2_mm, y2_mm, caption)

    print(f"[INFO] 非点収差: Z5={c5 * scale_mm:+.4f} mm、Z6={c6 * scale_mm:+.4f} mm、"
          f"合成（開口円上のモデルRMS）={amplitude_rad * scale_mm:.4f} mm")
    if angle_deg is not None:
        print(f"[INFO] 非点収差の正の軸: +xから+y向きに {angle_deg:.2f}°（180°周期）")
    print(f"[INFO] 二次変形（中心から開口縁への換算差）: x²={x2_mm:+.4f} mm、y²={y2_mm:+.4f} mm")


def _fit_raw_phase(aperture, basis, used):
    """Fit equal-weight phase residuals modulo 2 pi, retaining the pointing tilt."""
    # Adjacent phase differences initialize the fit even for a large phase ramp.
    gradients, differences = [], []
    for left, right in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        adjacent = used[left] & used[right]
        gradients.append((basis[right][adjacent] - basis[left][adjacent])[:, 1:])
        differences.append(np.angle(aperture[right][adjacent] * aperture[left][adjacent].conj()))
    design = basis[used]
    field = aperture[used]
    slopes = _fit_modes(np.vstack(gradients), np.concatenate(differences))
    piston = np.angle(np.mean(np.exp(1j * (np.angle(field) - design[:, 1:] @ slopes))))
    coefficients = np.r_[piston, slopes]
    for _ in range(20):
        residual = np.angle(field * np.exp(-1j * (design @ coefficients)))
        change = _fit_modes(design, residual)
        coefficients += change
        if np.max(np.abs(change)) < 1e-10:
            coefficients[0] = np.angle(np.exp(1j * coefficients[0]))
            return coefficients
    raise ValueError("生の開口面位相のゼルニケフィットが収束しませんでした。")


def _beam_from_aperture(field):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))


def _beam_errors(reference, model, cells):
    """Relative L2 errors and reference-power-weighted circular phase RMS."""
    ref, pred = reference[cells], model[cells]
    norm = np.linalg.norm(ref)
    errors = dict(complex_nrmse=np.nan, amplitude_nrmse=np.nan, phase_wrms_deg=np.nan)
    if norm > 0:
        errors["complex_nrmse"] = np.linalg.norm(pred - ref) / norm
        errors["amplitude_nrmse"] = np.linalg.norm(np.abs(pred) - np.abs(ref)) / norm
        valid = (np.abs(pred) > 0) & (np.abs(ref) > 0)
        if valid.any():
            delta = np.angle(pred[valid] * ref[valid].conj(), deg=True)
            errors["phase_wrms_deg"] = np.sqrt(np.average(delta**2, weights=np.abs(ref[valid])**2))
    return errors


@plt.rc_context({"font.size": 12, "axes.labelsize": 12, "axes.titlesize": 14,
                 "xtick.labelsize": 11, "ytick.labelsize": 11, "figure.titlesize": 15})
def _plot_zernike_beams(path, observed, models, valid, axes, center, nulls, caption):
    az, el = axes
    az0, el0 = center
    ix, iy = np.argmin(abs(az - az0)), np.argmin(abs(el - el0))
    scale = np.max(abs(observed[valid]))
    limit = 1.55 * nulls[1]
    labels = ("Measured", "Z1–4", "Z1–6", "Disk (measured phase)")
    colors = ("#222222", "#c95712", "#0069b3", "#228468")
    fields = [observed, *models.values()]

    def db(values):
        return 20 * np.log10(np.maximum(abs(values) / scale, 1e-6))

    fig, panels = plt.subplots(3, 4, figsize=(17, 12), layout="constrained")
    for col, (field, label) in enumerate(zip(fields, labels)):
        for row in (0, 1):
            ax = panels[row, col]
            if row == 0:
                data, title = db(field), label
            elif col == 0:
                data, title = np.angle(field, deg=True), "Measured phase [deg]"
            else:
                data = db(field - observed)
                title = f"|{label if col < 3 else 'Disk'} − measured|"
            phase_map = row == 1 and col == 0
            image = ax.pcolormesh(az, el, np.where(valid, data, np.nan), shading="nearest",
                                  cmap="twilight" if phase_map else "magma",
                                  vmin=-180 if phase_map else -45, vmax=180 if phase_map else 0)
            if phase_map:
                fig.colorbar(image, ax=ax, shrink=0.75, ticks=[-180, 0, 180])
            elif row == 0 and col == 3:
                fig.colorbar(image, ax=panels[:2, :], shrink=0.8, label="Amplitude / measured peak [dB]")
            for radius in nulls:
                ax.add_patch(plt.Circle(center, radius, fill=False, ls=":", lw=1, color="white"))
            ax.set(aspect="equal", xlim=(az0-limit, az0+limit), ylim=(el0-limit, el0+limit),
                   xlabel="Az [arcmin]", title=title)
            if col == 0:
                ax.set_ylabel("El [arcmin]")

    cuts = (("Az", az, np.s_[iy, :], az0, f"El = {el[iy]:+.2f}′"),
            ("El", el, np.s_[:, ix], el0, f"Az = {az[ix]:+.2f}′"))
    for direction, (angle, coord, cut, origin, fixed) in enumerate(cuts):
        amp_ax, phase_ax = panels[2, direction], panels[2, direction + 2]
        for col, (field, label, color) in enumerate(zip(fields, labels, colors)):
            values = np.where(valid[cut], field[cut], np.nan)
            style = dict(color=color, label=label, lw=1.7, ls=("-", "--", "-", ":")[col])
            amp_ax.plot(coord, db(values), marker="." if col == 0 else None, **style)
            phase_ax.plot(coord, np.angle(values, deg=True), marker=("o", "^", "s", "x")[col],
                          ms=4, color=color, ls="none", label=label)
        for ax in (amp_ax, phase_ax):
            ax.set(xlim=(origin-limit, origin+limit), xlabel=f"{angle} [arcmin]", title=fixed)
            ax.grid(alpha=0.2)
        amp_ax.set(ylim=(-45, 3), ylabel="Amplitude [dB]")
        phase_ax.set(ylim=(-185, 185), ylabel="Phase [deg]")
    fig.legend(*panels[2, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, -0.04), ncol=4, fontsize=12, frameon=False)
    fig.suptitle(caption)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def zernike_beam_diagnostics(folder, aperture, X, Y, fit_mask, diameter, wavelength,
                             observed, valid, axes, fit_result, beam_name, elevation_deg):
    """Forward model the beam with fixed illumination and one joint raw-phase fit."""
    radius_m = diameter / 2
    disk = np.hypot(X, Y) < radius_m
    basis = _noll_basis(X, Y, radius_m)
    used = fit_mask & disk & np.isfinite(aperture) & (abs(aperture) > 0)
    coefficients = _fit_raw_phase(aperture, basis, used)
    valid = valid & np.isfinite(observed)
    if not valid.any() or np.max(abs(observed[valid])) == 0:
        raise ValueError("比較可能なビーム測定点がありません。")
    az, el = axes
    if fit_result is None:
        iy, ix = np.unravel_index(np.argmax(np.where(valid, abs(observed), -1)), observed.shape)
        center = (az[ix], el[iy])
    else:
        center = tuple(fit_result["parameters"][1:3])

    amplitude = np.where(disk, abs(aperture), 0)
    phase4 = basis[..., :4] @ coefficients[:4]
    phase6 = basis @ coefficients
    fields = {
        "z1_4": amplitude * np.exp(1j * phase4),
        "z1_6": amplitude * np.exp(1j * phase6),
        "disk": np.where(disk, aperture, 0),
    }
    models = {name: _beam_from_aperture(field) for name, field in fields.items()}
    np.savez_compressed(folder / "zernike_beam_fields.npz", x_m=X[0], y_m=Y[:, 0],
                        az_arcmin=az, el_arcmin=el, fit_mask=used, valid_cells=valid,
                        observed_beam=observed, raw_aperture=aperture,
                        **{"aperture_" + key: value for key, value in fields.items()},
                        **{"beam_" + key: value for key, value in models.items()})
    # The first two nulls of a uniformly illuminated disk define fixed comparison bands.
    nulls = np.array([1.22, 2.23]) * wavelength / diameter / ARCMIN
    separation = np.hypot(az[None, :] - center[0], el[:, None] - center[1])
    regions = {"main": valid & (separation < nulls[0]),
               "first_sidelobe": valid & (separation >= nulls[0]) & (separation < nulls[1]),
               "all": valid}
    metadata = dict(beam_file=beam_name, elevation_deg=elevation_deg, diameter_m=diameter,
                    wavelength_m=wavelength, fit_pixels=int(used.sum()),
                    center_az_arcmin=center[0], center_el_arcmin=center[1],
                    first_null_arcmin=nulls[0], second_null_arcmin=nulls[1])
    modes = pd.DataFrame(dict(noll=np.arange(1, 7), phase_rad=coefficients,
                              equivalent_mm=coefficients * 1000 * wavelength / (4 * np.pi)))
    modes.assign(**metadata).to_csv(folder / "zernike_beam_coefficients.csv", index=False)
    rows = []
    for region, cells in regions.items():
        for name, model in models.items():
            record = dict(**metadata, region=region, cells=int(cells.sum()), model=name)
            rows.append(dict(**record, reference="measured", **_beam_errors(observed, model, cells)))
            if name != "disk":
                rows.append(dict(**record, reference="disk", **_beam_errors(models["disk"], model, cells)))
    table = pd.DataFrame(rows)
    table.to_csv(folder / "zernike_beam_comparison.csv", index=False)
    caption = f"{beam_name}   •   {diameter:g} m   •   Raw phase fit   •   Rings at 1.22 and 2.23 λ/D"
    if elevation_deg is not None:
        caption += f"   •   Elevation {elevation_deg:g}°"
    _plot_zernike_beams(folder / "zernike_beam_comparison.png", observed, models, valid,
                        axes, center, nulls, caption)
    print("[INFO] 生の開口面位相 [rad]: " + ", ".join(
        f"Z{i}={value:+.6f}" for i, value in enumerate(coefficients, 1)))
    for region in regions:
        subset = table[(table.reference == "measured") & (table.region == region)]
        print(f"[INFO] {region} 複素ビーム相対誤差: " + ", ".join(
            f"{row.model}={row.complex_nrmse:.2%}" for row in subset.itertuples()))


def pointing_consistency(folder, aperture, plane, radius, fit_mask, diameter, fit_max,
                         offset, fit_result, fit_beam):
    """Test how measured nonplanar phase changes the same Gaussian beam-center estimator."""
    plane_field = np.abs(aperture) * np.exp(1j * plane)
    rim = (radius > fit_max) & (radius < diameter / 2)
    cases = (
        ("plane_only", plane_field),
        ("measured_phase_on_fit_annulus", np.where(fit_mask, aperture, plane_field)),
        ("rim_phase_replaced_by_plane", np.where(rim, plane_field, aperture)),
        ("physical_aperture_only", np.where(radius < diameter / 2, aperture, 0)),
    )
    center = np.asarray(fit_result["parameters"][1:3]) + offset
    rows = []

    def record(name, result):
        position = np.asarray(result["parameters"][1:3]) + offset
        delta = position - center
        rows.append(dict(case=name, az_arcmin=position[0], el_arcmin=position[1],
                         delta_az_arcsec=delta[0] * 60, delta_el_arcsec=delta[1] * 60,
                         delta_total_arcsec=np.hypot(*delta) * 60,
                         residual_rms_fraction=result["residual_rms_fraction"]))

    record("original", fit_result)
    for name, field in cases:
        beam = _beam_from_aperture(field)
        try:
            result = fit_beam(np.abs(beam))
        except (ValueError, RuntimeError) as exc:
            print(f"[WARN] Pointing consistency {name}: {exc}")
            continue
        record(name, result)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "pointing_consistency.csv", index=False)
    n_folded = np.count_nonzero(fit_mask & (np.abs(np.angle(aperture)) > np.deg2rad(135)))
    print(f"[INFO] 位相平面フィット内の180度補正画素数: {n_folded}/{np.count_nonzero(fit_mask)}")
    print(f"[INFO] 開口面から再計算したビーム中心（外周: {fit_max:g}–{diameter/2:g} m）:")
    for row in rows:
        print(f"  {row['case']}: Az={row['az_arcmin']:+.6f}', El={row['el_arcmin']:+.6f}', "
              f"元のガウス中心との差={row['delta_total_arcsec']:.3f} arcsec")
    print(f"[INFO] 位相傾斜とビーム中心の比較: {folder / 'pointing_consistency.csv'}")
