"""Exercise the Nero trial and stop paths without opening CAN or a camera."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from deploy import nero_hardware as hw
from env.interface_spec import FrozenMLPPolicy, PROJECT_ROOT, load_env_spec


class HardwareChecks(unittest.TestCase):
    def setUp(self):
        self.spec = replace(load_env_spec(), max_episode_steps=2)
        self.now = 100.0
        self.robot = Mock(blocked=False)
        self.robot.arm.has_comm_error.return_value = False
        self.plane = np.array([0.12, 0, 0, 0])
        self.offset = np.array([0.05, 0])
        self.pose = np.array([0.59, 0, *self.plane])
        self.target = np.array([0.55, 0])
        self.samples = []
        self.read_cube = Mock(side_effect=lambda: (np.array([0.46, 0]), self.now))

    def run_trial(self, policy):
        def advance(duration):
            self.now += duration

        clock = SimpleNamespace(monotonic=lambda: self.now, time=lambda: self.now, sleep=advance)
        with patch.object(hw, "time", clock), patch.object(hw, "read_robot") as feedback:
            feedback.side_effect = lambda *_args, **_kw: ({}, self.pose, self.now)
            return hw.run_trial(self.robot, policy, self.read_cube, self.target,
                                self.plane, self.offset, self.spec, self.samples)

    def test_trial_bounds_and_history(self):
        policy = Mock(use_history=True)
        policy.act.return_value = np.array([1, 1])
        self.read_cube.side_effect = iter([
            (np.array([0.46, 0]), self.now),
            (np.array([0.46, 0]), self.now + 0.05),
            (self.target, self.now + 0.10),
        ])
        result = self.run_trial(policy)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["first_hit_s"], 0.1)
        self.assertEqual(result["endpoint_error_m"], 0)
        self.assertEqual(self.robot.arm.move_l.call_count, 2)
        np.testing.assert_allclose(self.robot.arm.move_l.call_args.args[0], [0.60, 0.02, *self.plane])
        first, second = [call.args[0].reshape(5, 8) for call in policy.act.call_args_list]
        np.testing.assert_equal(first, np.repeat(first[:1], 5, axis=0))
        np.testing.assert_equal(second[:4], first[1:])
        np.testing.assert_equal(second[-1, -2:], [1, 1])

    def test_all_groups_use_the_actual_exported_weights(self):
        for group in "ABCD":
            with self.subTest(group=group):
                self.samples.clear()
                self.robot.arm.move_l.reset_mock()
                policy = FrozenMLPPolicy.from_npz(PROJECT_ROOT / f"checkpoints/group_{group}/seed_0.npz")
                self.assertEqual(self.run_trial(policy)["end_reason"], "time_limit")
                self.assertEqual(self.robot.arm.move_l.call_count, 2)

    def test_invalid_input_prevents_movement(self):
        policy = Mock(use_history=False)
        policy.act.return_value = np.array([np.nan, 0])
        with self.assertRaisesRegex(RuntimeError, "finite action"):
            self.run_trial(policy)
        self.robot.arm.move_l.assert_not_called()

    def test_stale_camera_prevents_movement(self):
        self.read_cube.side_effect = None
        self.read_cube.return_value = (self.target, self.now - 1)
        with self.assertRaisesRegex(RuntimeError, "Camera sample is stale"):
            self.run_trial(Mock(use_history=False))
        self.robot.arm.move_l.assert_not_called()

    def test_expired_tick_prevents_movement(self):
        def slow_camera():
            self.now += self.spec.control_dt * 1.5
            return self.target, self.now

        self.read_cube.side_effect = slow_camera
        policy = Mock(use_history=False)
        policy.act.return_value = np.zeros(2)
        with self.assertRaisesRegex(TimeoutError, "tick expired"):
            self.run_trial(policy)
        self.robot.arm.move_l.assert_not_called()

    def test_multiple_flange_frames_must_be_fresh(self):
        self.robot.arm._parser = SimpleNamespace(**{
            name: SimpleNamespace(timestamp=self.now) for name in (*hw.JOINT_FRAMES, *hw.POSE_FRAMES)
        })
        self.robot.arm._parser.end_pose_xy.timestamp -= 1
        with patch.object(hw.time, "time", return_value=self.now):
            with self.assertRaisesRegex(RuntimeError, "end_pose_xy"):
                hw.read_robot(self.robot, enabled=False)
        self.robot.arm.get_flange_pose.assert_not_called()

    def test_can_error_blocks_any_further_motion(self):
        self.robot.arm.has_comm_error.return_value = True
        with self.assertRaisesRegex(RuntimeError, "CAN communication failed"):
            self.run_trial(FrozenMLPPolicy.from_npz(PROJECT_ROOT / "checkpoints/group_A/seed_0.npz"))
        with self.assertRaisesRegex(RuntimeError, "CAN communication failed"):
            hw.stop_motion(self.robot)
        self.robot.arm.move_l.assert_not_called()
        self.robot.hold_or_stop.assert_not_called()

    def test_status_two_holds_checked_joints_without_damping(self):
        state = {"feedback": {"status": 2, "error": 0, "enabled": True},
                 "gripper": {}, "q_deg": [0] * 7}
        self.robot.status.return_value = state
        self.robot.checked_target.return_value = np.zeros(7)
        with patch.object(hw, "require_frames"):
            hw.stop_motion(self.robot)
        self.robot.arm.move_j.assert_called_once_with([0] * 7)
        self.robot.hold_or_stop.assert_not_called()
        self.robot.arm.electronic_emergency_stop.assert_not_called()
        self.assertTrue(self.robot.blocked)

    def test_entry_point_logs_trial_and_closes_robot(self):
        checkpoint = PROJECT_ROOT / "checkpoints/group_A/seed_0.npz"
        state = {"feedback": {"motion_status": 0}}
        pose = np.array([0.28, 0, *self.plane])
        perception = SimpleNamespace(read_cube=lambda: ([0.44, 0], hw.time.monotonic()))
        direct = SimpleNamespace(DirectNero=lambda _config: self.robot)
        result = {"success": True, "end_reason": "time_limit", "endpoint_error_m": 0}
        modules = {"pi0_control.direct_control": direct, "test_perception": perception}
        with (
            TemporaryDirectory() as temp,
            patch.dict(sys.modules, modules),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(hw, "PROJECT_ROOT", Path(temp)),
            patch.object(hw, "read_robot", return_value=(state, pose, 0)),
            patch.object(hw, "run_trial", return_value=result),
            patch.object(hw, "stop_motion") as stop,
        ):
            control_root = Path(temp) / "control"
            control_package = control_root / "pi0_control"
            control_package.mkdir(parents=True)
            (control_package / "direct_control.py").touch()
            (control_package / "direct_config.json").write_text('{"speed_percent": 3}', encoding="utf-8")
            hw.main([
                "--nero-root", str(control_root), "--checkpoint", str(checkpoint),
                "--perception", "test_perception:read_cube", "--target-xy", "0.55", "0",
                "--flange-plane", "0.12", "0", "0", "0", "--pusher-offset-xy", "0.05", "0",
            ])
            (log_path,) = Path(temp).glob("results/hardware/nero_*.json")
            self.assertTrue(json.loads(log_path.read_text(encoding="utf-8"))["success"])
            stop.assert_called_once_with(self.robot)
        self.robot.arm.set_motion_mode.assert_called_once_with("l")
        self.robot.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
