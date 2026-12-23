"""Regression coverage for the padded raster and nominal coordinate mapping."""
import unittest
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET

import numpy as np
from corr_fringe import frinz_batches, offset_tasks_for_scan
from group_up_txt_prd import prd_offset_at
from holography_mc import noise_sigmas


class CenteredRaster(unittest.TestCase):
    def test_full_grid_and_lag(self):
        scan = ET.fromstring('<process><skip>39</skip><length>82</length></process>')
        start = datetime(2026, 7, 3, 8, 21, 40)
        end = start + timedelta(seconds=41)
        for axis in ('az', 'el'):
            for direction in (-1, 1):
                a, b = -60 * direction, 60 * direction
                records = [(start, a, 12), (end, b, 12)] if axis == 'az' else [(start, 12, a), (end, 12, b)]
                for half in (False, True):
                    for lag in (-1000, 0, 1000):
                        tasks = offset_tasks_for_scan(scan, .5, scan_half=half, lag_ms=lag)
                        self.assertEqual(len(tasks), 81)
                        coordinates = []
                        for task in tasks:
                            self.assertEqual(task['length'], task['nominal_length'])
                            self.assertGreaterEqual(task['skip'], 0)
                            self.assertLessEqual(task['skip'] + task['length'], 43000)
                            self.assertEqual(task['skip'] - task['nominal_skip'], lag)
                            epoch = start + timedelta(seconds=task['nominal_skip']/1000 - 1)
                            point = prd_offset_at(records, [start, end], epoch, task['length']/1000,
                                                  0, scan_axis=axis, centered_raster=True)
                            coordinates.append(point[0 if axis == 'az' else 1])
                        np.testing.assert_allclose(coordinates, np.linspace(a, b, 81))

    def test_legacy_window_still_accepted(self):
        scan = ET.fromstring('<process><skip>40</skip><length>81</length></process>')
        self.assertEqual(len(offset_tasks_for_scan(scan, .5)), 82)

    def test_large_lag_keeps_nominal_grid_and_skips_only_empty_windows(self):
        for padding in (0, 1):
            scan = ET.fromstring(f'<process><skip>0</skip><length>{41 + 2*padding}</length></process>')
            for half in (False, True):
                for sign in (-1, 1):
                    tasks = offset_tasks_for_scan(scan, .5, scan_half=half,
                                                  lag_ms=sign * (1000 + padding * 1000),
                                                  centered_raster=True)
                    centers = [t['nominal_skip'] + t['nominal_length']/2 for t in tasks]
                    np.testing.assert_allclose(centers, np.arange(81)*500 + 500 + padding*1000)
                    edge = 0 if sign < 0 else 80
                    self.assertTrue(tasks[edge]['zero_fill'])
                    self.assertEqual(tasks[edge]['length'], 0)
                    self.assertEqual(tasks[edge - sign]['length'], 250)
                    batches = frinz_batches(tasks, half)
                    self.assertEqual(sorted(i for batch in batches for i in batch),
                                     [i for i in range(81) if i != edge])
                    for batch in batches:
                        first = tasks[batch[0]]
                        self.assertGreaterEqual(first['skip'], 0)
                        self.assertLessEqual(first['skip'] + first['length'] * len(batch),
                                             (41 + 2*padding) * 1000)

    def test_empty_windows_are_fixed_zeros_in_noise_trials(self):
        sigma, imputed = noise_sigmas([0, 1, 0], [0, 10, 0], [0, .5, .5])
        np.testing.assert_allclose(sigma, [0, .1, .1])
        np.testing.assert_array_equal(imputed, [False, False, True])
        with self.assertRaises(ValueError):
            noise_sigmas([1], [10], [0])


if __name__ == '__main__':
    unittest.main()
