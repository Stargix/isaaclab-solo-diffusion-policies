import numpy as np
from dataclasses import replace

from .command_geometry_audit import integrate, label
from scripts.diffusion_policy.train.data.dataset import DemoSequence, SpatialHindsightDataset


def test_constant_body_twist():
    pos, yaw = integrate(np.tile([1., 0., 1.], (100, 1)), .02)
    np.testing.assert_allclose(pos[-1], [np.sin(2), 1 - np.cos(2), 0.])
    np.testing.assert_allclose(yaw[-1], 2.)


def test_same_pose_history_produces_same_label():
    pos, yaw = integrate(np.tile([.5, .1, .3], (100, 1)), .02)
    height = np.full(len(pos), .29)
    quat = np.column_stack((np.cos(yaw / 2), np.zeros_like(yaw),
                            np.zeros_like(yaw), np.sin(yaw / 2)))
    np.testing.assert_allclose(label(pos, height, .02, yaw=yaw),
                               label(pos, height, .02, quat=quat), atol=2e-6)


def test_command_control_changes_only_geometry_at_nonzero_anchor():
    commands = np.tile([.5, .1, .3], (120, 1))
    xyz, yaw = integrate(commands, .02)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))]
    achieved = xyz.copy()
    achieved[:, 0] *= .35
    achieved_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(achieved[:, :2], axis=0), axis=1))]
    quat = np.tile([1., 0., 0., 0.], (121, 1))
    height = np.full(121, .29)
    demo = DemoSequence("", "", np.empty((121, 0)), np.empty((121, 0)),
                        achieved, quat, achieved_arc, None, height, command_path=(xyz, yaw, arc))
    dataset = SpatialHindsightDataset.__new__(SpatialHindsightDataset)
    dataset.goal_horizon_steps = 100
    dataset.goal_source = "achieved"
    dataset.goal_representation = "hindsight_geom_profile16"
    dataset.dt = .02
    dataset.v_req_clip = 2.
    from scripts.diffusion_policy.train.conditioning.goal_builder import WAYPOINT_TIME_OFFSETS_S
    dataset.waypoint_time_offsets_s = WAYPOINT_TIME_OFFSETS_S
    actual = dataset._goal_for_state(demo, 12)
    baseline = dataset._goal_for_state(replace(demo, command_path=None), 12)
    nom_pos, nom_yaw = integrate(commands[12:112], .02)
    nominal = label(nom_pos, height[12:113], .02, yaw=nom_yaw)
    geometry = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14]
    unchanged = [2, 5, 8, 11, 12, 15]
    np.testing.assert_array_equal(actual[unchanged], baseline[unchanged])
    np.testing.assert_allclose(actual[geometry], nominal[geometry], atol=2e-6)
    assert not np.allclose(actual[geometry], baseline[geometry])
