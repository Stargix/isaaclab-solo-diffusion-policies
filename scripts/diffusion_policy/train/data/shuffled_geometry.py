"""Utilities for a paired, offline-only geometry mismatch control.

The caller supplies already stratified base sample indices from one split.
No training entry point uses this module until dataset preflight succeeds.
"""
import hashlib
from collections import Counter, defaultdict

import numpy as np


GEOMETRY = (0, 1, 3, 4, 6, 7, 9, 10, 13, 14)


def donor_permutation(demo_ids, strata, seed):
    """Return positions of distinct-demo donors, bijectively within each stratum."""
    demo_ids = np.asarray(demo_ids)
    if len(demo_ids) != len(strata):
        raise ValueError('demo_ids and strata differ in length')
    groups = {}
    for i, key in enumerate(strata):
        groups.setdefault(tuple(key), {}).setdefault(int(demo_ids[i]), []).append(i)
    rng = np.random.default_rng(seed)
    donors = np.full(len(demo_ids), -1, dtype=np.int64)
    for key in sorted(groups):
        demos = groups[key]
        names = list(demos)
        rng.shuffle(names)
        blocks = []
        for name in names:
            block = np.asarray(demos[name], dtype=np.int64)
            rng.shuffle(block)
            blocks.append(block)
        order = np.concatenate(blocks)
        largest = max(map(len, blocks))
        if largest * 2 > len(order):
            raise ValueError(f'infeasible donor stratum {key}: {len(order)} samples, largest demo {largest}')
        offset = int(rng.integers(largest, len(order) - largest + 1))
        donors[order] = np.roll(order, offset)
    if np.any(donors < 0) or len(np.unique(donors)) != len(donors):
        raise AssertionError('donor map is not a permutation')
    if np.any(demo_ids == demo_ids[donors]):
        raise AssertionError('same-demonstration donor')
    return donors


def pace_strata(posture_signatures, padding, speeds, bin_width=0.05):
    """Create fixed strata; callers must separately handle infeasible bins.

    Posture signatures must describe the whole height-command history, not
    the skill label. Padding describes the available history at the anchor.
    """
    speeds = np.asarray(speeds, dtype=float)
    if bin_width <= 0 or not np.isfinite(speeds).all() or (speeds < 0).any():
        raise ValueError('invalid speeds or bin width')
    if len(posture_signatures) != len(speeds) or len(padding) != len(speeds):
        raise ValueError('stratification vectors differ in length')
    return [(tuple(posture), int(pad), int(np.floor(speed / bin_width)))
            for posture, pad, speed in zip(posture_signatures, padding, speeds)]


def mapping_digest(donors):
    return hashlib.sha256(np.asarray(donors, dtype='<i8').tobytes()).hexdigest()


def replace_geometry(recipient, donor):
    result = dict(recipient)
    target = recipient['goal_hist'].clone()
    source = donor['goal_hist']
    if target.shape != source.shape or target.shape[-1] != 16:
        raise ValueError('expected matching profile16 histories')
    target[..., list(GEOMETRY)] = source[..., list(GEOMETRY)]
    result['goal_hist'] = target
    return result


class ShuffledGeometryDataset:
    """Apply a prevalidated base-sample mapping to a single dataset split.

    Both split indices and mapping use base indices (before symmetry expansion).
    The symmetry variant is shared by recipient and donor.
    """

    def __init__(self, dataset, base_indices, donors):
        self.dataset = dataset
        self.base_indices = np.asarray(base_indices, dtype=np.int64)
        self.donors = np.asarray(donors, dtype=np.int64)
        if self.base_indices.ndim != 1 or self.donors.shape != self.base_indices.shape:
            raise ValueError('base indices and donor positions must be matching vectors')
        if len(np.unique(self.base_indices)) != len(self.base_indices):
            raise ValueError('base indices must be unique')
        if np.any(self.base_indices < 0) or np.any(self.base_indices >= len(dataset.samples)):
            raise ValueError('invalid base sample index')
        if not np.array_equal(np.sort(self.donors), np.arange(len(self.donors))):
            raise ValueError('donors must permute the split')
        demos = np.array([dataset.samples[i].demo_idx for i in self.base_indices])
        if np.any(demos == demos[self.donors]):
            raise ValueError('recipient and donor share a demonstration')

    def __len__(self):
        return len(self.base_indices) * self.dataset._symmetry_count

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        base, symmetry = divmod(index, self.dataset._symmetry_count)
        recipient = int(self.base_indices[base]) * self.dataset._symmetry_count + symmetry
        donor = int(self.base_indices[self.donors[base]]) * self.dataset._symmetry_count + symmetry
        return replace_geometry(self.dataset[recipient], self.dataset[donor])


def build_split(dataset, expanded_indices, seed):
    """Build a fixed mapping with widening pace bins only when necessary."""
    n_sym = dataset._symmetry_count
    base = np.asarray(expanded_indices[::n_sym], dtype=np.int64) // n_sym
    groups = defaultdict(list)
    demos = np.array([dataset.samples[i].demo_idx for i in base])
    speeds = np.empty(len(base))
    for j, i in enumerate(base):
        sample = dataset.samples[i]
        demo = dataset.demos[sample.demo_idx]
        start = max(0, sample.anchor_step - dataset.history)
        last = max(0, sample.anchor_step - 1)
        end = last + dataset.goal_horizon_steps
        heights = np.rint(demo.desired_base_height[start:end + 1] * 1000).astype(int)
        pattern = tuple(heights[np.r_[True, heights[1:] != heights[:-1]]])
        groups[pattern, max(0, dataset.history - sample.anchor_step)].append(j)
        speeds[j] = np.clip((demo.cumulative_xy[end] - demo.cumulative_xy[last])
                            / (dataset.goal_horizon_steps * dataset.dt), 0, dataset.v_req_clip)
    if not np.isfinite(speeds).all():
        raise ValueError("non-finite donor pace")
    strata = [None] * len(base)
    widths = {}
    for key, positions in groups.items():
        for width in (.05, .10, .20, .40, .80, 1.60, float("inf")):
            bins = defaultdict(Counter)
            for j in positions:
                bins[int(speeds[j] / width)][demos[j]] += 1
            if all(2 * max(c.values()) <= sum(c.values()) for c in bins.values()):
                break
        else:
            raise ValueError(f"infeasible posture/padding group {key}")
        widths[str(key)] = width if np.isfinite(width) else None
        for j in positions:
            strata[j] = (*key, int(speeds[j] / width))
    donors = donor_permutation(demos, strata, seed)
    wrapper = ShuffledGeometryDataset(dataset, base, donors)
    delta = abs(speeds - speeds[donors])
    probes = np.random.default_rng(seed + 10).choice(len(base), min(len(base), 1024), replace=False)
    before, after = [], []
    for j in probes:
        x = dataset.goal_for_sample(base[j])
        y = dataset.goal_for_sample(base[donors[j]])
        before.append(x)
        after.append(y)
    before, after = np.asarray(before), np.asarray(after)
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("nonfinite sampled geometry")
    for values in (before, after):
        if not np.allclose(np.linalg.norm(values[:, 13:15], axis=1), 1, atol=.001):
            raise ValueError("invalid sampled terminal yaw")
    table = np.zeros((3, 3), dtype=int)
    np.add.at(table, (np.sign(before[:, 10]).astype(int) + 1,
                      np.sign(after[:, 10]).astype(int) + 1), 1)
    return wrapper, dict(samples=len(base), digest=mapping_digest(base[donors]),
                         bin_widths=widths, mean_pace_delta=float(delta.mean()),
                         p95_pace_delta=float(np.quantile(delta, .95)),
                         terminal_lateral_sign_table=table.tolist(),
                         sampled_identical_geometry=int(np.sum(np.all(
                             before[:, GEOMETRY] == after[:, GEOMETRY], axis=1))))
