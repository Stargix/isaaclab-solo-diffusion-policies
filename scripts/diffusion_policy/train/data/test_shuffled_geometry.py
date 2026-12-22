import unittest

import numpy as np
import torch

from .shuffled_geometry import donor_permutation, mapping_digest, replace_geometry, ShuffledGeometryDataset, pace_strata


class GeometryShuffleTest(unittest.TestCase):
    def test_bijective_different_demos_and_reproducible(self):
        ids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        strata = [(0,)] * 4 + [(1,)] * 4
        donors = donor_permutation(ids, strata, 17)
        self.assertEqual(len(set(donors)), len(ids))
        self.assertTrue(np.all(ids != ids[donors]))
        self.assertEqual(mapping_digest(donors), mapping_digest(donor_permutation(ids, strata, 17)))
        self.assertTrue(all(strata[i] == strata[j] for i, j in enumerate(donors)))

    def test_impossible_stratum_rejected(self):
        with self.assertRaises(ValueError):
            donor_permutation([0, 0, 0, 1], [(0,)] * 4, 1)

    def test_strata_are_stable_and_validate_speeds(self):
        self.assertEqual(pace_strata([(17, 29), (17, 29)], [0, 1], [.12, .19]),
                         [((17, 29), 0, 2), ((17, 29), 1, 3)])
        with self.assertRaises(ValueError):
            pace_strata([(17,)], [0], [float('nan')])

    def test_geometry_only_and_no_mutation(self):
        x = {'goal_hist': torch.zeros(8, 16), 'actions': torch.randn(16, 12)}
        y = {'goal_hist': torch.ones(8, 16)}
        result = replace_geometry(x, y)
        self.assertTrue(torch.equal(x['goal_hist'], torch.zeros(8, 16)))
        self.assertTrue(torch.equal(result['actions'], x['actions']))
        self.assertTrue(torch.equal(result['goal_hist'][:, [2, 5, 8, 11, 12, 15]], torch.zeros(8, 6)))
        self.assertEqual(result['goal_hist'].sum().item(), 80)

    def test_wrapper_preserves_symmetry_and_split(self):
        class Sample:
            def __init__(self, demo):
                self.demo_idx = demo

        class Dataset:
            samples = [Sample(0), Sample(1), Sample(2)]
            _symmetry_count = 2

            def __getitem__(self, index):
                return {'goal_hist': torch.full((8, 16), float(index)),
                        'actions': torch.tensor(index)}

        dataset = ShuffledGeometryDataset(Dataset(), [0, 2], [1, 0])
        value = dataset[1]
        self.assertEqual(value['actions'].item(), 1)
        self.assertEqual(value['goal_hist'][0, 0].item(), 5)
        self.assertEqual(value['goal_hist'][0, 2].item(), 1)
        with self.assertRaises(ValueError):
            ShuffledGeometryDataset(Dataset(), [0, 2], [0, 1])
