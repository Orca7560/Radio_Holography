"""Run make -C mc_native all before testing to include all compiled variants."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from holography_mc import grid_layout, run_monte_carlo
from mc_native.benchmark import verify


HERE = Path(__file__).resolve().parents[1]
BUILT = [lang for lang in ("cpp", "rust", "fortran")
         if (HERE / "mc_native" / (lang + ".so")).exists()]


def fixture():
    # Odd/even rectangular grid, duplicate, gaps, overlapping ON & sample selection,
    # a zero exposure and samples outside the ON time range.
    x, y = np.meshgrid(np.arange(6.) - 2.5, np.arange(5.) - 2)
    pix = np.r_[0:13, 12, 15:30]
    layout = grid_layout(x.flat[pix], y.flat[pix], x[0], y[:, 0])
    field = np.exp(1j * np.linspace(2.7, 4.1, len(pix)))
    sigma = np.linspace(.005, .08, len(pix))
    sigma[3] = field[3] = 0
    return dict(field=field, sigma=sigma, times=np.arange(len(pix), dtype=float),
                on_indices=np.array([1, 14, len(pix)-2]), measurement_indices=np.arange(len(pix)),
                layout=layout, x=x, y=y, fit_mask=(x*x + y*y < 6),
                rms_masks=[x != 0, y < 0], wavelength=.0355, trials=131, seed=42,
                normalize_amplitude=True)


class NativeTests(unittest.TestCase):
    def test_reject_unsupported_options(self):
        for option in ({"linear_fit": True}, {"method": "pchip"}, {"normalize_amplitude": False},
                       {"backend": "missing"}):
            data = dict(fixture(), backend="cpp")
            data.update(option)
            with self.subTest(option=option), self.assertRaises(ValueError):
                run_monte_carlo(**data)

    @unittest.skipUnless(BUILT, "compile at least one native backend")
    def test_native_results(self):
        data = fixture()
        reference = run_monte_carlo(**data, backend="numpy")
        for name in BUILT:
            for workers in ("1", "4"):
                progress = []
                with self.subTest(name=name, workers=workers), patch.dict(
                        os.environ, HOLOGRAPHY_MC_WORKERS=workers):
                    result = run_monte_carlo(**data, backend=name,
                                             progress=lambda i, n: progress.append(i))
                    verify(reference, result)
                    self.assertEqual(progress, list(range(1, data["trials"]+1)))

    @unittest.skipUnless(BUILT, "compile at least one native backend")
    def test_reject_empty_rms_region(self):
        data = fixture()
        data["rms_masks"] = [np.zeros_like(data["fit_mask"])]
        with self.assertRaisesRegex(ValueError, "nonempty"):
            run_monte_carlo(**data, backend=BUILT[0])


if __name__ == "__main__":
    unittest.main()
