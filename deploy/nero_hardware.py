"""Run a frozen planar-pushing policy with the Nero controller over official CAN."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path
from statistics import median
import sys
from threading import Lock
import time

import numpy as np

from env.interface_spec import (
    ACTION_DIM,
    DEFAULT_HISTORY_LEN,
    OBS_DIM,
    PROJECT_ROOT,
    FrozenMLPPolicy,
    build_observation,
    clip_and_scale_action,
    load_env_spec,
)
from wrappers import HistoryStack


JOINT_FRAMES = ("joint_12", "joint_34", "joint_56", "joint_7")
POSE_FRAMES = ("end_pose_xy", "end_pose_zrx", "end_pose_ryrz")
MAX_POSE_AGE = 0.15
MAX_CAMERA_AGE = 0.15
HEIGHT_TOLERANCE = 0.002
ANGLE_TOLERANCE = np.deg2rad(2)


def require_can(robot):
    if robot.arm.has_comm_error():
        raise RuntimeError(f"CAN communication failed: {robot.arm.get_comm_error()}")


def require_frames(arm, names, max_age):
    # SDK getters can combine messages from different CAN frames under one timestamp.
    frames = [getattr(arm._parser, name, None) for name in names]
    now = time.time()
    for name, frame in zip(names, frames):
        if frame is None or not -0.02 <= now - frame.timestamp <= max_age:
            raise RuntimeError(f"Missing or stale Nero feedback: {name}")


def measure_can_latency(robot, count):
    query_id = 0x4AF
    query = bytes.fromhex("0100000000000000")
    spacing_s = 1.05
    observer = robot._observer
    original_send, original_recv = observer.original_send, observer.original_recv
    lock = Lock()
    sent_times = []
    replies = []
    samples = []
    version = None

    def is_version_frame(frame):
        return (frame.arbitration_id == query_id and not frame.is_error_frame
                and not frame.is_extended_id and not frame.is_remote_frame and not frame.is_fd)

    def send(msg, *args, **kwargs):
        if not is_version_frame(msg) or bytes(msg.data) not in (query[:1], query):
            raise RuntimeError("CAN latency measurement only allows the version query")
        with lock:
            sent_times.append(time.perf_counter_ns())
        return original_send(msg, *args, **kwargs)

    def recv(*args, **kwargs):
        frame = original_recv(*args, **kwargs)
        received_at = time.perf_counter_ns()
        if frame is not None and frame.is_rx and is_version_frame(frame):
            payload = bytes(frame.data)
            if len(payload) == len(query) and payload != query:
                with lock:
                    replies.append((received_at, f"{payload[6]}.{payload[7]:02d}"))
        return frame

    observer.original_send, observer.original_recv = send, recv
    try:
        before = observer.snapshot()
        for index in range(count):
            require_can(robot)
            require_frames(robot.arm, JOINT_FRAMES, 0.7)
            state = robot.status()
            gripper = state["gripper"]
            if (state["feedback"]["error"] or state["feedback"]["status"] not in (0, 2, 6)
                    or (gripper is not None and gripper["error"])):
                raise RuntimeError("Nero reported a fault before the CAN query")

            with lock:
                sent_times.clear()
                replies.clear()
            started_at = time.perf_counter_ns()
            info = robot.arm.get_firmware(timeout=1.0, min_interval=1.0)
            finished_at = time.perf_counter_ns()
            with lock:
                if len(sent_times) != 1 or len(replies) != 1:
                    raise RuntimeError("Expected one CAN version request and one reply")
                sent_at = sent_times[0]
                received_at, reply_version = replies[0]
            if (not info or info.get("software_version") != reply_version
                    or (version is not None and version != reply_version)
                    or not started_at <= sent_at <= received_at <= finished_at):
                raise RuntimeError("CAN version reply did not match the request")

            version = reply_version
            samples.append({"host_round_trip_ms": round((received_at - sent_at) / 1e6, 4),
                            "sdk_call_ms": round((finished_at - started_at) / 1e6, 4)})
            if index + 1 < count:
                time.sleep(max(0, spacing_s - (time.perf_counter_ns() - sent_at) / 1e9))

        require_can(robot)
        after = observer.snapshot()
        if (after["comm_error"] or after["tx_errors"] != before["tx_errors"]
                or after["error_frames"] != before["error_frames"]
                or after["tx_attempts"] - before["tx_attempts"] != count
                or after["tx_returned"] - before["tx_returned"] != count):
            raise RuntimeError("CAN bus counters did not confirm a clean measurement")
    finally:
        observer.original_send, observer.original_recv = original_send, original_recv

    return {"test": "software_version_query_round_trip", "software_version": version,
            "min_query_spacing_s": spacing_s, "injected_latency_ms": 0, "motion_sent": False,
            "sample_count": count,
            "host_round_trip_median_ms": round(median(row["host_round_trip_ms"] for row in samples), 4),
            "samples": samples}


def read_robot(robot, *, enabled):
    require_can(robot)
    require_frames(robot.arm, JOINT_FRAMES, 0.7)
    state = robot.check_motion_state()
    if enabled and not state["feedback"]["enabled"]:
        raise RuntimeError("The Nero controller lost all-axis enable")
    require_frames(robot.arm, POSE_FRAMES, MAX_POSE_AGE)
    message = deepcopy(robot.arm.get_flange_pose())
    if message is None or not -0.02 <= time.time() - message.timestamp <= MAX_POSE_AGE:
        raise RuntimeError("Missing or stale Nero flange pose")
    pose = np.asarray(message.msg, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise RuntimeError("Nero flange pose must contain six finite values")
    return state, pose, message.timestamp


def checked_pusher_xy(pose, flange_plane, pusher_offset, spec):
    angle_error = (pose[3:] - flange_plane[1:] + np.pi) % (2 * np.pi) - np.pi
    if abs(pose[2] - flange_plane[0]) > HEIGHT_TOLERANCE or np.any(abs(angle_error) > ANGLE_TOLERANCE):
        raise RuntimeError("Nero flange has left the specified pushing plane or orientation")
    pusher_xy = pose[:2] + pusher_offset
    if not in_workspace(pusher_xy, spec):
        raise RuntimeError("Pusher is outside the workspace")
    return pusher_xy


def in_workspace(xy, spec):
    x, y = xy
    return spec.workspace_x_bounds[0] <= x <= spec.workspace_x_bounds[1] and (
        spec.workspace_y_bounds[0] <= y <= spec.workspace_y_bounds[1]
    )


def read_cube_sample(read_cube, spec):
    xy, captured_at = read_cube()
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all() or not in_workspace(xy, spec):
        raise RuntimeError("Camera must provide a valid cube position in the Nero workspace")
    if not 0 <= time.monotonic() - captured_at <= MAX_CAMERA_AGE:
        raise RuntimeError("Camera sample is stale or has an invalid capture timestamp")
    return xy, captured_at


def stop_motion(robot):
    if robot.blocked:
        return
    require_can(robot)
    require_frames(robot.arm, JOINT_FRAMES, 0.7)
    state = robot.status()
    if state["gripper"] is None:
        raise RuntimeError("Nero gripper feedback was lost before holding")
    feedback = state["feedback"]
    if feedback["status"] == 2 and not feedback["error"]:
        robot.check_motion_state(allow_target_error=True)
        if feedback["enabled"]:
            target = robot.checked_target(state["q_deg"])
            robot.arm.set_motion_mode("j")
            robot.arm.move_j(target.tolist())
        robot.blocked = True
        return
    robot.hold_or_stop()


def run_trial(robot, policy, read_cube, target_xy, flange_plane, pusher_offset, spec, samples):
    previous_action = np.zeros(ACTION_DIM, dtype=np.float32)
    history = HistoryStack(1, DEFAULT_HISTORY_LEN) if policy.use_history else None
    lower = np.array([spec.workspace_x_bounds[0], spec.workspace_y_bounds[0]])
    upper = np.array([spec.workspace_x_bounds[1], spec.workspace_y_bounds[1]])
    started = time.monotonic()
    deadline = started + spec.max_episode_steps * spec.control_dt
    result = {"success": False, "first_hit_s": None, "end_reason": "time_limit"}
    # Sample once at the horizon as well, so the final command has an observed outcome.
    for step in range(spec.max_episode_steps + 1):
        scheduled = started + step * spec.control_dt
        time.sleep(max(0, scheduled - time.monotonic()))
        cube_xy, captured_at = read_cube_sample(read_cube, spec)
        _, pose, pose_timestamp = read_robot(robot, enabled=True)
        ee_xy = checked_pusher_xy(pose, flange_plane, pusher_offset, spec)
        now = time.monotonic()
        distance = float(np.linalg.norm(cube_xy - target_xy))
        sample = {
            "elapsed_s": now - started,
            "cube_xy_m": cube_xy.tolist(),
            "pusher_xy_m": ee_xy.tolist(),
            "distance_to_target_m": distance,
            "camera_age_ms": 1000 * (now - captured_at),
            "flange_feedback_age_ms": 1000 * (time.time() - pose_timestamp),
        }
        samples.append(sample)
        if not result["success"] and distance <= spec.target_radius and started <= captured_at <= deadline:
            result.update(success=True, first_hit_s=captured_at - started)
        if step == spec.max_episode_steps or now >= deadline:
            break

        obs = build_observation(ee_xy, cube_xy, target_xy, previous_action, spec.workspace_center)
        if history is not None:
            obs = (history.reset(obs[None]) if step == 0 else history.push(obs[None]))[0]
        action = np.asarray(policy.act(obs))
        if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
            raise RuntimeError("Policy must produce two finite action values")
        previous_action, target = clip_and_scale_action(action, ee_xy, spec)
        # The shared scaler uses float32. Round-off at the hard bounds must never widen them.
        target = np.clip(target.astype(float), np.maximum(lower, ee_xy - spec.max_delta_xy),
                         np.minimum(upper, ee_xy + spec.max_delta_xy))
        flange_target = np.concatenate((target - pusher_offset, flange_plane)).tolist()

        require_can(robot)
        sent_at = time.monotonic()
        if sent_at >= deadline:
            break
        if sent_at - scheduled >= spec.control_dt or sent_at - captured_at > MAX_CAMERA_AGE:
            raise TimeoutError("Control tick expired before sending the Cartesian command")
        sample.update(action=previous_action.tolist(), commanded_pusher_xy_m=target.tolist(),
                      command_started_s=sent_at - started)
        robot.arm.move_l(flange_target)
        sample["sdk_send_ms"] = 1000 * (time.monotonic() - sent_at)
        require_can(robot)
        if time.monotonic() >= scheduled + spec.control_dt:
            raise TimeoutError("Nero SDK send exceeded the 20 Hz control period")

    result["endpoint_error_m"] = samples[-1]["distance_to_target_m"]
    result["elapsed_s"] = time.monotonic() - started
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nero-root", type=Path, default=PROJECT_ROOT.parent)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hardware-check", action="store_true", help="Read feedback without commanding motion")
    mode.add_argument("--can-latency", nargs="?", const=20, type=int, metavar="COUNT",
                      help="Measure CAN version-query round-trip latency (default 20 samples)")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--perception", help="module:callable providing (cube_xy_m, capture_monotonic_s)")
    parser.add_argument("--target-xy", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--flange-plane", type=float, nargs=4, metavar=("Z", "ROLL", "PITCH", "YAW"))
    parser.add_argument("--pusher-offset-xy", type=float, nargs=2, metavar=("X", "Y"))
    args = parser.parse_args(argv)
    if args.can_latency is not None and args.can_latency < 1:
        parser.error("--can-latency requires a positive sample count")

    report = None
    if not args.hardware_check and args.can_latency is None:
        spec = load_env_spec()
        if any(value is None for value in (args.checkpoint, args.perception, args.target_xy,
                                          args.flange_plane, args.pusher_offset_xy)):
            parser.error("A trial requires --checkpoint, --perception, --target-xy, --flange-plane and --pusher-offset-xy")
        target_xy = np.asarray(args.target_xy)
        flange_plane = np.asarray(args.flange_plane)
        pusher_offset = np.asarray(args.pusher_offset_xy)
        if not np.isfinite([*target_xy, *flange_plane, *pusher_offset]).all() or not in_workspace(target_xy, spec):
            parser.error("Use finite geometry and place the target inside the Nero workspace")
        if np.any(np.abs(flange_plane[1:]) > [np.pi, np.pi / 2, np.pi]):
            parser.error("Flange orientation exceeds the SDK Euler angle range")
        module, separator, name = args.perception.partition(":")
        if not separator or not module or not name:
            parser.error("--perception must name a module:callable")
        read_cube = getattr(import_module(module), name)
        policy = FrozenMLPPolicy.from_npz(args.checkpoint)
        if policy.use_history and policy.history_len != DEFAULT_HISTORY_LEN:
            parser.error("History policy must use the frozen five-frame interface")
        probe = policy.act(np.zeros(OBS_DIM * (DEFAULT_HISTORY_LEN if policy.use_history else 1), dtype=np.float32))
        if probe.shape != (ACTION_DIM,) or not np.isfinite(probe).all():
            parser.error("Checkpoint failed the frozen observation/action contract")
        read_cube_sample(read_cube, spec)
        report = {"group": policy.group, "seed": policy.seed, "checkpoint": str(args.checkpoint),
                  "target_xy_m": args.target_xy, "flange_plane": args.flange_plane,
                  "pusher_offset_xy_m": args.pusher_offset_xy, "samples": []}
        folder = PROJECT_ROOT / "results" / "hardware"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        log_path = folder / f"nero_{stamp}.json"

    nero_root = args.nero_root.resolve()
    if not (nero_root / "pi0_control" / "direct_control.py").is_file():
        parser.error("--nero-root must point to the nero_gpt_control checkout")
    sys.path.insert(0, str(nero_root))
    from pi0_control.direct_control import DirectNero  # Uses the same SDK, CAN lock and safety checks as ACT.

    config_path = nero_root / "pi0_control" / "direct_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    speed_percent = int(config["speed_percent"])
    robot = DirectNero(config)
    control_started = False
    try:
        robot.connect()
        if args.can_latency is not None:
            print(json.dumps(measure_can_latency(robot, args.can_latency)))
            return
        state, pose, _ = read_robot(robot, enabled=False)
        if args.hardware_check:
            print(json.dumps({"flange_pose_m_rad": pose.tolist(), **state}, ensure_ascii=False))
            return

        start_xy = checked_pusher_xy(pose, flange_plane, pusher_offset, spec)
        if state["feedback"]["motion_status"] != 0:
            raise RuntimeError("Nero must be stationary before starting a pushing trial")
        if not (spec.init_ee_x_range[0] <= start_xy[0] <= spec.init_ee_x_range[1] and
                spec.init_ee_y_range[0] <= start_xy[1] <= spec.init_ee_y_range[1]):
            raise RuntimeError("Place the tool at the shared starting position for the trial")
        cube_xy, _ = read_cube_sample(read_cube, spec)
        if np.linalg.norm(cube_xy - target_xy) < spec.min_init_cube_target_dist:
            raise RuntimeError("Move the cube to the shared starting position away from the target")

        robot.arm.set_joint_limits_enabled(True)
        robot.arm.set_auto_set_motion_mode_enabled(False)
        control_started = True
        require_can(robot)
        robot.enable()
        read_robot(robot, enabled=True)
        robot.arm.set_speed_percent(speed_percent)
        robot.arm.set_motion_mode("l")
        report.update(run_trial(robot, policy, read_cube, target_xy, flange_plane,
                                pusher_offset, spec, report["samples"]))
    except BaseException as error:
        if report is not None:
            report.update(end_reason="aborted", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            if control_started:
                stop_motion(robot)
        except BaseException as error:
            report["stop_error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            try:
                robot.close()
            finally:
                if report is not None:
                    log_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print(f"Hardware trial log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
