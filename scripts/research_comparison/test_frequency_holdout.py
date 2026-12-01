from pathlib import Path

import numpy as np

from .analyze_frequency_holdout import condition, sections_for
from .frequency_holdout import BASE, jobs_for


def test_matching_case_matrix():
    actors = [{"id": "h42", "family": "hierarchy", "checkpoint": "h.pt"},
              {"id": "wc42", "family": "diffusion", "checkpoint": "wc.pt"}]
    jobs = jobs_for(actors, {"reference":"wc.pt", "walk":"w.pt", "crouch":"c.pt"},
                    Path("bank"), Path("out"))
    assert len(jobs) == 32
    for actor in actors:
        own = [j for j in jobs if j["actor"] == actor["id"]]
        assert {j["family"] for j in own} == set(BASE)
        assert sum(j["expected"] for j in own) == 384
        assert max(j["expected"] for j in own) == 32
        assert all(j["args"][j["args"].index("--exec_horizon")+1] == "4" for j in own)


def test_posture_diagnostic_keeps_unobserved_and_bad_sections():
    edges = (0., 2., 4.)
    p = np.linspace(0., 4., 401)
    height = np.where(p < 2., .2932, .1705)
    assert all(s["conforms"] for s in sections_for(p, height, edges, (.2932, .1705)))
    assert not sections_for(p, np.full_like(p, .2932), edges, (.2932, .1705))[1]["conforms"]
    assert not sections_for(p[:250], height[:250], edges, (.2932, .1705))[1]["complete"]
    assert not any(s["conforms"] for s in sections_for(p[:0], height[:0], edges, (.2932, .1705)))


def test_repeated_start_profiles_have_four_exact_transitions():
    meta = {"path_shape":"hard_waypoint", "repeat":0, "requested_speed_m_s":.35,
            "path_cumulative_m":[0., 4.], "height_segment_m":.8}
    for name, targets in (("repeat_walk", [.2932,.1705,.2932,.1705,.2932]),
                          ("repeat_crouch",[.1705,.2932,.1705,.2932,.1705])):
        key, edges, actual = condition(dict(meta, height_schedule_m=targets), name)
        assert key[-1] == name and tuple(targets) == actual
        assert edges == (0., .8, 1.6, 2.4, 3.2, 4.)
