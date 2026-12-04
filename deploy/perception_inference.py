"""Four-point top_cam calibration and bounded planar inference. Coordinates are metres."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from env.interface_spec import FrozenMLPPolicy, build_observation, clip_and_scale_action, load_env_spec

# Intersections of the four border centre lines in the supplied scene XML.
BORDER_XY = [[.655, .255], [.655, -.255], [.245, -.255], [.245, .255]]
TOP_CAM_PIXELS = [[157, 109], [482, 109], [482, 370], [157, 370]]


def xy(value):
    point = np.asarray(value, dtype=np.float32)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Expected two finite coordinates")
    return point


class TableCamera:
    def __init__(self, pixels=TOP_CAM_PIXELS, world=BORDER_XY, size=(640, 480),
                 axis_xy=(.45, 0), height_ratio=(.85 - .0507) / (.85 - .004)):
        """Click ordered matching corners. Height scaling applies to a vertical camera only.
        For a tilted camera, calibrate at the marker plane and set height_ratio=1.
        """
        corners, coords = (np.asarray(points, np.float32) for points in (pixels, world))
        for points in (corners, coords):
            if points.shape != (4, 2) or not np.isfinite(points).all() or not cv2.isContourConvex(points):
                raise ValueError("Supply four ordered, convex, non-collinear corners")
        self.h = cv2.getPerspectiveTransform(corners, coords)
        self.axis = xy(axis_xy)
        self.ratio = float(height_ratio)
        if not 0 < self.ratio <= 1:
            raise ValueError("Invalid height ratio")
        self.size = tuple(size)

    def locate(self, rgb):
        """Return (pixel centre, cube XY) or None for an absent/ambiguous top marker."""
        if rgb.shape != (self.size[1], self.size[0], 3) or rgb.dtype != np.uint8:
            raise ValueError("RGB image does not match calibration resolution or type")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        # The scene XML marks the cube with a bright, low-saturation square.
        mask = cv2.inRange(hsv, (0, 0, 220), (179, 35, 255))
        n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        scale = self.size[1] / 480
        candidates = [i for i in range(1, n)
                      if 12*scale <= stats[i, cv2.CC_STAT_WIDTH] <= 36*scale
                      and 12*scale <= stats[i, cv2.CC_STAT_HEIGHT] <= 36*scale
                      and stats[i, cv2.CC_STAT_AREA] >= 220*scale**2]
        if len(candidates) != 1:
            return None
        uv = centres[candidates[0]].astype(np.float32)
        projected = cv2.perspectiveTransform(uv.reshape(1, 1, 2), self.h).reshape(2)
        return uv, self.axis + self.ratio * (projected - self.axis)


@dataclass
class Command:
    action: np.ndarray
    delta_xy: np.ndarray


class Inference:
    """Call reset() per episode. Supply the previously issued action explicitly."""
    def __init__(self, policy, spec=None):
        self.policy = policy
        self.spec = spec or load_env_spec()
        self.history = deque(maxlen=policy.history_len if policy.use_history else 1)

    @classmethod
    def load(cls, path):
        return cls(FrozenMLPPolicy.from_npz(path))

    def reset(self):
        self.history.clear()

    def from_positions(self, ee_xy, cube_xy, target_xy, last_action):
        ee = xy(ee_xy)
        obs = build_observation(ee, xy(cube_xy), xy(target_xy), xy(last_action), self.spec.workspace_center)
        if not self.history:
            self.history.extend([obs] * self.history.maxlen)
        else:
            self.history.append(obs)
        raw = xy(self.policy.act(np.concatenate(self.history)))
        action, desired = clip_and_scale_action(raw, ee, self.spec)
        delta = desired - ee
        if np.max(np.abs(delta)) > self.spec.max_delta_xy + 1e-6:
            raise ValueError("Measured end effector outside permitted workspace")
        return Command(action, delta)

    def from_frame(self, camera, rgb, ee_xy, target_xy, last_action):
        detection = camera.locate(rgb)
        if detection is None:
            self.reset()
            return None
        uv, cube = detection
        return uv, cube, self.from_positions(ee_xy, cube, target_xy, last_action)
