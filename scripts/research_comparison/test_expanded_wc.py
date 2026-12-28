from types import SimpleNamespace

import numpy as np
import pytest

from .analyze_expanded_wc import paired_pace, transition
from .expanded_wc import ceiling


def test_shared_envelope_depends_on_geometry():
    x = np.linspace(0, 4, 101, dtype=np.float32)
    xy = np.column_stack([x, np.zeros_like(x)])
    assert ceiling(SimpleNamespace(xy=xy, yaw=np.zeros_like(x))) == pytest.approx(1.)
    assert ceiling(SimpleNamespace(xy=xy, yaw=2*x)) < .85


def test_transition_uses_individual_crossing_and_requires_sections():
    s = np.linspace(1.5, 2.5, 101)
    h = .29 - .12 * np.clip((s - 1.75) / .5, 0, 1)
    ok = [{"conforms": True}] * 2
    result = transition(s, h, 2., (.29, .17), .02, ok)
    assert result["duration_s"] == pytest.approx(.6)
    assert result["start_offset_m"] == pytest.approx(-.15)
    assert transition(s, h, 2., (.29, .17), .02, [{"conforms": False}, ok[0]]) is None


def test_pace_pairs_keep_non_arrivals_in_denominator():
    r = dict(actor="p42", condition=("procedural", 0, .5, "walk_to_crouch"),
             in_envelope=True, endpoint_error=None, on_time=False)
    f = dict(r, pace="scalar_frozen", entry_error=None)
    d = dict(r, pace="checkpoint", entry_error=.01, on_time=True)
    result = paired_pace([d, f])[0]
    assert result["entry_error"] == dict(dynamic_n=1, fixed_n=0, paired_n=0, paired_mae=None)
    assert result["on_time"] == [1, 0]
