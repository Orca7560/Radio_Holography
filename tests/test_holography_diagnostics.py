import tempfile
from contextlib import redirect_stdout
from io import StringIO
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from holography_diagnostics import aperture_result, fit_zernike_astigmatism, row_directions, tilt_diagnostics
from holography_mc import calibrate_amplitude, calibrate_phase


class HolographyDiagnosticsTests(unittest.TestCase):
    def test_astigmatism_with_asymmetric_mask_and_other_phase_modes(self):
        radius = 16.0
        X, Y = np.meshgrid(np.arange(-16, 17), np.arange(-16, 17, 2))
        x, y = X / radius, Y / radius
        rho_squared = x**2 + y**2
        expected_z5 = -0.32 * np.sqrt(6) * (2 * x * y)
        expected_z6 = 0.18 * np.sqrt(6) * (x**2 - y**2)
        phase = 0.1 + 0.8 * x - 0.7 * y + 0.5 * (2 * rho_squared - 1) + expected_z5 + expected_z6
        mask = (np.hypot(X, Y) >= 2) & (np.hypot(X, Y) <= 14) & (X > -3)
        phase[1, -7] = np.nan
        original = phase.copy()

        c5, c6, components, used = fit_zernike_astigmatism(phase, X, Y, mask, radius)

        np.testing.assert_allclose([c5, c6], [-0.32, 0.18], atol=1e-12)
        np.testing.assert_allclose(components, [expected_z5, expected_z6], atol=1e-12)
        np.testing.assert_array_equal(used, mask & np.isfinite(phase))
        np.testing.assert_array_equal(phase, original)

    def test_direction_spacing_and_tilt_reference(self):
        wavelength = 3e8 / 8.448e9
        arcmin = np.pi / 10800
        az = np.arange(-60., 61., 1.5) + .35
        el = np.arange(-58.5, 59., 3.) - .15
        x = (np.arange(len(az)) - len(az) // 2) * wavelength / (len(az) * 1.5 * arcmin)
        y = (np.arange(len(el)) - len(el) // 2) * wavelength / (len(el) * 3 * arcmin)
        X, Y = np.meshgrid(x, y)
        true_ax, true_ay, true_piston = .03, -.02, .12
        field = (np.hypot(X, Y) < 16) * np.exp(1j * (true_ax * X + true_ay * Y + true_piston))
        beam = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))
        result = aperture_result(beam, az, el, wavelength, 32, 3)
        self.assertAlmostEqual(result['period_y'], wavelength / (3 * arcmin))
        self.assertAlmostEqual(result['period_x'], 2 * result['period_y'])
        np.testing.assert_allclose(result['coeff'], [true_ax, true_ay, true_piston], atol=1e-12)
        with tempfile.TemporaryDirectory() as directory:
            output = StringIO()
            with redirect_stdout(output):
                tilt_diagnostics(Path(directory), result, (az, el), wavelength, .1, -.2, None)
            row = pd.read_csv(Path(directory) / 'tilt_pointing.csv').iloc[0]
            residual = np.array([true_ax, true_ay]) * wavelength / (2*np.pi*arcmin)
            center = np.array([az[len(az)//2], el[len(el)//2]]) + residual + [.1, -.2]
            np.testing.assert_allclose([row.tilt_residual_az_arcmin, row.tilt_residual_el_arcmin], residual)
            np.testing.assert_allclose([row.tilt_center_az_arcmin, row.tilt_center_el_arcmin], center)
            self.assertAlmostEqual(row.tilt_center_total_arcsec, np.hypot(*center) * 60)
            self.assertAlmostEqual(row.piston_deg, np.rad2deg(true_piston))
            self.assertIn('a_x = +3.00000000e-02 rad/m', output.getvalue())
            self.assertIn(f"Az={center[0]:+.6f}'", output.getvalue())

    def test_classify_both_axes(self):
        df = pd.DataFrame({'Az_Rate_arcmin_s': [3, 3, -3, -3, 0],
                           'El_Rate_arcmin_s': [0, 0, 0, 0, 0]})
        az = np.array([-1., 1., 1., -1., 0.])
        el = np.array([1., 1., -1., -1., 0.])
        expected = [1, 1, -1, -1, 0]
        np.testing.assert_array_equal(row_directions(df, np.arange(5), 'az', az, el), expected)
        reversed_rates = df.rename(columns={'Az_Rate_arcmin_s': 'El_Rate_arcmin_s',
                                           'El_Rate_arcmin_s': 'Az_Rate_arcmin_s'})
        np.testing.assert_array_equal(row_directions(reversed_rates, np.arange(5), 'el', el, az), expected)
        np.testing.assert_array_equal(row_directions(pd.DataFrame(index=range(5)), np.arange(5), 'az', az, el), expected)

    def test_interpolation_methods_hold_endpoints(self):
        times = 1.7e9 + np.arange(9.)
        field = (2 + .01 * np.arange(9)) * np.exp(1j * .02 * np.arange(9))
        on = np.array([1, 3, 5, 7])
        for method in ('linear', 'cubic', 'pchip'):
            calibrated, phase, _ = calibrate_phase(field, times, on, method=method)
            calibrated, amplitude = calibrate_amplitude(calibrated, times, on, method=method)
            np.testing.assert_allclose(calibrated[1:8], 1, atol=1e-12)
            self.assertEqual(phase[0], phase[1])
            self.assertEqual(amplitude[-1], amplitude[-2])


if __name__ == '__main__':
    unittest.main()
