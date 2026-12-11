"""Translate head turns and nods into discrete game controls."""

from collections import deque
from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite
from statistics import median

DEFAULT_TURN_DEGREES = 10.0
DEFAULT_NOD_DEGREES = 11.0
DOWN_THRESHOLD_RATIO = 8.5 / DEFAULT_NOD_DEGREES
TRACKING_LOSS_SECONDS = 0.24
HORIZONTAL = ("Left", "Right")
VERTICAL = ("Down", "Up")


@dataclass(frozen=True, slots=True)
class HeadPose:
    yaw: float
    pitch: float
    roll: float = 0


def player_pose(matrix, mirrored_camera: bool = False) -> HeadPose | None:
    # The third column points forward from the face in MediaPipe's Y-up camera space.
    x, y, z = (float(matrix[row, 2]) for row in range(3))
    yaw = degrees(atan2(x, z))
    pitch = degrees(atan2(y, hypot(x, z)))
    roll = degrees(atan2(float(matrix[1, 0]), float(matrix[0, 0])))
    if not all(map(isfinite, (yaw, pitch, roll))) or abs(yaw) > 65 or abs(pitch) > 55:
        return None

    # An unmirrored feed shows the player's right shoulder on camera-left.
    sign = 1 if mirrored_camera else -1
    return HeadPose(sign * yaw, pitch, sign * roll)


def smooth(before: float, after: float, elapsed: float) -> float:
    delta = after - before
    # Deliberate motion passes through in the current frame at normal webcam rates.
    weight = min(1.0, elapsed / 0.042 + abs(delta) / 22)
    return before + weight * delta


class AxisGate:
    def __init__(self, negative_threshold: float, positive_threshold: float):
        self.negative_threshold = negative_threshold
        self.positive_threshold = positive_threshold
        self.reset()

    def reset(self) -> None:
        self.held = 0
        self.peak = 0.0
        self.return_point: float | None = None

    def threshold(self, sign: int) -> float:
        return self.positive_threshold if sign > 0 else self.negative_threshold

    def candidate(self, angle: float, step: float) -> int:
        if self.held:
            held_angle = self.held * angle
            threshold = self.threshold(self.held)
            if held_angle <= threshold * 0.55:
                self.reset()
            else:
                # A partial return followed by a fresh pulse can repeat the same move.
                self.peak = max(self.peak, held_angle)
                if self.peak - held_angle >= max(3.0, threshold * 0.38):
                    self.return_point = held_angle if self.return_point is None else min(self.return_point, held_angle)
                if (
                    self.return_point is not None
                    and held_angle >= threshold
                    and held_angle - self.return_point >= max(3.4, threshold * 0.40)
                    and self.held * step > 0.25
                ):
                    return self.held
                return 0

        sign = 1 if angle > 0 else -1
        return sign if sign * angle >= self.threshold(sign) and sign * step > 0.25 else 0

    def hold(self, sign: int, angle: float) -> None:
        self.held = sign
        self.peak = sign * angle
        self.return_point = None

    def resume(self, angle: float) -> None:
        self.reset()
        sign = 1 if angle >= 0 else -1
        if abs(angle) >= self.threshold(sign):
            self.hold(sign, angle)


class HeadTurnDetector:
    def __init__(
        self, yaw_threshold: float, pitch_threshold: float = DEFAULT_NOD_DEGREES,
        down_threshold: float | None = None,
    ):
        self.horizontal = AxisGate(yaw_threshold, yaw_threshold)
        self.vertical = AxisGate(
            down_threshold if down_threshold is not None else max(6.0, pitch_threshold * DOWN_THRESHOLD_RATIO),
            pitch_threshold,
        )
        self.center: HeadPose | None = None
        self.calibration: deque[tuple[float, HeadPose]] = deque()
        self.filtered: HeadPose | None = None
        self.previous: tuple[float, HeadPose] | None = None
        self.direction: str | None = None

    @property
    def needs_center(self) -> bool:
        return self.center is None

    @property
    def pose(self) -> HeadPose | None:
        if self.filtered is None or self.center is None:
            return self.filtered
        return HeadPose(
            self.filtered.yaw - self.center.yaw,
            self.filtered.pitch - self.center.pitch,
            self.filtered.roll - self.center.roll,
        )

    def _calibrate(self, pose: HeadPose, now: float) -> None:
        self.filtered = pose
        if abs(pose.yaw) > 23 or abs(pose.pitch) > 32:
            self.calibration.clear()
            return
        if self.calibration:
            last = self.calibration[-1][1]
            if max(abs(pose.yaw - last.yaw), abs(pose.pitch - last.pitch)) > 5:
                self.calibration.clear()
        self.calibration.append((now, pose))

        if now - self.calibration[0][0] >= 0.16 and len(self.calibration) >= 4:
            yaw = [item.yaw for _, item in self.calibration]
            pitch = [item.pitch for _, item in self.calibration]
            if max(max(yaw) - min(yaw), max(pitch) - min(pitch)) <= 7:
                self.center = HeadPose(median(yaw), median(pitch), median(item.roll for _, item in self.calibration))
                self.filtered = self.center
            self.calibration.popleft()

    def update(self, pose: HeadPose | None, now: float) -> str | None:
        elapsed = now - self.previous[0] if self.previous else float("inf")
        if elapsed > TRACKING_LOSS_SECONDS:
            self.calibration.clear()
            self.filtered = None
            self.direction = None
        if pose is None:
            self.calibration.clear()
            return None

        if self.previous and 0 < elapsed <= 0.06:
            previous = self.previous[1]
            if max(abs(pose.yaw - previous.yaw), abs(pose.pitch - previous.pitch)) > 42:
                # A large single-frame jump is more likely a tracking error than motion.
                return None
        self.previous = now, pose

        if self.center is None:
            self._calibrate(pose, now)
            return None

        before = self.filtered
        self.filtered = pose if before is None else HeadPose(
            smooth(before.yaw, pose.yaw, elapsed),
            smooth(before.pitch, pose.pitch, elapsed),
            smooth(before.roll, pose.roll, elapsed),
        )
        relative = self.pose
        yaw, pitch = relative.yaw, relative.pitch
        if before is None:
            # Use the first recovered pose as a starting point for each axis.
            # A turn already in progress shouldn't send a key on re-entry.
            self.horizontal.resume(yaw)
            self.vertical.resume(pitch)
            return None

        yaw_step = self.filtered.yaw - before.yaw
        pitch_step = self.filtered.pitch - before.pitch
        h = self.horizontal.candidate(yaw, yaw_step)
        v = self.vertical.candidate(pitch, pitch_step)
        h_motion = abs(yaw_step) / self.horizontal.positive_threshold
        v_motion = abs(pitch_step) / self.vertical.threshold(v or -1)

        # A shallow down nod needs its own downward motion. Ignore pitch
        # spillover from a much faster side turn and slow downward drift.
        yaw_moving_outward = yaw * yaw_step > 0
        if v < 0 and abs(pitch) < self.vertical.positive_threshold and (
            pitch_step > -max(0.45, elapsed * 14) or (yaw_moving_outward and h_motion > 1.35 * v_motion)
        ):
            v = 0

        if h and v:
            # One diagonal excursion should not emit a second key a frame later.
            if h_motion >= v_motion:
                self.vertical.hold(v, pitch)
                v = 0
            else:
                self.horizontal.hold(h, yaw)
                h = 0

        if h:
            self.horizontal.hold(h, yaw)
            self.direction = HORIZONTAL[1] if h > 0 else HORIZONTAL[0]
            return self.direction
        if v:
            self.vertical.hold(v, pitch)
            self.direction = VERTICAL[1] if v > 0 else VERTICAL[0]
            return self.direction

        if self.direction in HORIZONTAL and not self.horizontal.held:
            self.direction = None
        if self.direction in VERTICAL and not self.vertical.held:
            self.direction = None
        return None
