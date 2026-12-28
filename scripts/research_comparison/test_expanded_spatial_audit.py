import unittest

import numpy as np

from .analyze_frequency_holdout import sections_for
from .expanded_spatial_audit import adjusted_sections, local_change, settled_start, spatial_summary


class SpatialAuditTest(unittest.TestCase):
    def test_start_recovery_requires_uncensored_target(self):
        self.assertAlmostEqual(settled_start(4., 3.93, .25), .07)
        self.assertIsNone(settled_start(4., 3.6, .15))
        self.assertIsNone(settled_start(4., float("nan"), .25))

    def test_only_first_section_can_recover_coverage(self):
        p = np.linspace(.075, .95, 160)
        h = np.where(p < .5, .29, .17)
        edges, targets = (0., .5, 1.2), (.29, .17)
        self.assertFalse(sections_for(p, h, edges, targets)[0]["complete"])
        first, second = adjusted_sections(p, h, edges, targets, .07)
        self.assertTrue(first["conforms"])
        self.assertFalse(second["complete"])
        self.assertIsNone(adjusted_sections(p, h, edges, targets, .49))

    def test_local_crossing_both_directions(self):
        p = np.linspace(.5, 1.5, 51)
        for targets in ((.29, .17), (.17, .29)):
            h = np.interp(p, [.8, 1.2], targets)
            measured = local_change(p, h, 1., targets, .02, np.ones_like(p))
            self.assertAlmostEqual(measured["duration_s"], .24)
            self.assertAlmostEqual(measured["start_offset_m"], -.12)
            self.assertAlmostEqual(measured["end_offset_m"], .12)
            self.assertIsNone(local_change(p, np.full_like(p, targets[0]), 1., targets, .02, p))
            self.assertIsNone(local_change(p[:30], h[:30], 1., targets, .02, p[:30]))

    def test_local_peak_and_posture_stability_are_separate(self):
        p = np.linspace(0., 3., 301)
        h = np.interp(p, [.8, 1.2], [.29, .17])
        delta = np.ones_like(p)
        delta[100] = 5.
        result = local_change(p, h, 1., (.29, .17), .02, delta, np.full_like(p, .35))
        self.assertTrue(result["stable_before"] and result["stable_after"])
        self.assertEqual(result["action_delta_peak"], 5.)
        self.assertEqual(result["action_delta_reference_p95"], 1.)
        self.assertEqual(result["action_delta_reference_peak"], 1.)
        self.assertEqual(result["window_n"], result["reference_n"])
        speeds = np.where(np.abs(p - 1.) >= .6, .7, .35)
        self.assertEqual(local_change(p, h, 1., (.29, .17), .02, delta, speeds)["reference_n"], 0)
        h[p >= 1.25] = .24
        result = local_change(p, h, 1., (.29, .17), .02, delta)
        self.assertFalse(result["stable_after"])
        self.assertIsNone(result["action_delta_reference_p95"])

    def test_common_stable_and_matched_groups_are_distinct(self):
        rows = []
        for actor in ("path_diff42", "hierarchy42"):
            for i in range(3):
                p = np.linspace(0., 4., 401)
                h = np.interp(p, [1.8, 2.2], [.29, .17])
                if i == 1 and actor == "hierarchy42":
                    h[p > 2.24] = .27
                delta = np.ones_like(p)
                delta[200] = 3. + i
                speed = None if i == 2 else np.full_like(p, .35)
                rows.append(dict(actor=actor, pace="checkpoint", in_envelope=True,
                                 condition=("straight", i, .35, "walk_to_crouch"),
                                 adjusted_sections=None, all_sections=False,
                                 local_change=local_change(p, h, 2., (.29, .17), .02, delta, speed)))
        down, up = spatial_summary(rows)["common_path_diff_hierarchy"]
        self.assertEqual((down["common_cases"], down["stable_common_cases"], down["matched_stable_cases"]), (3, 2, 1))
        self.assertEqual(down["matched_stable_actors"]["path_diff42"]["action_delta_peak_excess"], 2.)
        self.assertIsNone(up["stable_actors"]["hierarchy42"]["duration_s"])
