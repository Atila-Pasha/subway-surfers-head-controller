"""Keep one player selected for the lifetime of a game session."""

from collections import deque
from dataclasses import dataclass
from math import hypot, log2

import cv2
import numpy as np

from head_turn import player_pose

REFERENCE_MATCH = 0.76
RECENT_MATCH = 0.55
MIN_REFERENCE_SIMILARITY = 0.34
MATCH_MARGIN = 0.10
CONTINUATION_WINDOW = 0.24
REACQUISITION_WINDOW = 0.85
ENROLLMENT_FRAMES = 3
FACE_EXTENTS = (10, 152, 234, 454)  # Forehead, chin, and sides of the face mesh.
ALIGNED_POINTS = np.float32(((12, 14), (36, 14), (24, 36)))


def normalized(values):
    centered = values.ravel() - values.mean()
    length = np.linalg.norm(centered)
    return centered / length if length > 0 else centered


@dataclass(frozen=True)
class Face:
    landmarks: list
    matrix: np.ndarray
    image_width: int
    image_height: int
    border: tuple[int, int]
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self):
        return self.x + self.width / 2, self.y + self.height / 2

    @property
    def size(self):
        return (self.width * self.height) ** 0.5


def pixel_points(landmarks, indices, width, height, border):
    pad_x, pad_y = border
    return np.array([
        (landmarks[i].x * (width + 2 * pad_x) - pad_x, landmarks[i].y * (height + 2 * pad_y) - pad_y)
        for i in indices
    ], dtype=np.float32)


def visible_faces(result, width, height, border=(0, 0)):
    for landmarks, matrix in zip(result.face_landmarks, result.facial_transformation_matrixes):
        points = pixel_points(landmarks, FACE_EXTENTS, width, height, border)
        if not np.isfinite(points).all():
            continue
        x, y = points.min(axis=0)
        face_width, face_height = points.max(axis=0) - (x, y)
        if min(face_width, face_height) >= 36:
            yield Face(landmarks, matrix, width, height, border, x, y, face_width, face_height)


class PlayerTracker:
    def __init__(self, mirrored_camera):
        self.hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
        self.mirrored_camera = mirrored_camera
        self.reference = None
        self.views = deque(maxlen=8)
        self.enrollment = []
        self.enrollment_at = None
        self.last_position = None
        self.last_feature = None
        self.last_seen = None

    def _describe(self, frame, face):
        height, width = frame.shape[:2]
        points = pixel_points(
            face.landmarks, (33, 133, 362, 263, 61, 291), face.image_width, face.image_height, face.border,
        )
        if not np.isfinite(points).all():
            return None
        # Align the eyes and mouth before comparing texture across changes in size and tilt.
        anchors = points.reshape(3, 2, 2).mean(axis=1)
        if (anchors < 0).any() or (anchors >= (width, height)).any():
            return None
        if abs(cv2.contourArea(anchors)) < 20:
            return None
        transform = cv2.getAffineTransform(anchors, ALIGNED_POINTS)
        patch = cv2.warpAffine(frame, transform, (48, 48), borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        luminance = gray.astype(np.float32)
        blurred = cv2.GaussianBlur(luminance, (0, 0), 3)
        detail = (luminance - blurred)[6:40, 6:42]
        if detail.std() < 1:
            return None
        # Gradient directions handle small pose changes. Local contrast and shading help
        # separate nearby faces whose eyes and mouth have similar outlines.
        return np.concatenate((
            normalized(self.hog.compute(gray)) * np.sqrt(0.55),
            normalized(detail) * np.sqrt(0.25),
            normalized(blurred[6:40, 6:42]) * np.sqrt(0.20),
        ))

    def _enroll(self, frame, faces, timestamp):
        height, width = frame.shape[:2]
        best = None
        best_score = 0
        for face in faces:
            x, y = face.center
            distance = hypot(x / width - 0.5, y / height - 0.5)
            if distance <= 0.30 and face.size >= min(width, height) * 0.12:
                score = face.size / (1 + 3 * distance)
                if score > best_score:
                    best, best_score = face, score

        pose = player_pose(best.matrix, self.mirrored_camera) if best else None
        if pose is None or abs(pose.yaw) > 20 or abs(pose.pitch) > 28:
            self.enrollment.clear()
            return None
        feature = self._describe(frame, best)
        if feature is None:
            self.enrollment.clear()
            return None
        if self.enrollment and (
            timestamp - self.enrollment_at > CONTINUATION_WINDOW
            or feature @ self.enrollment[0] < REFERENCE_MATCH
        ):
            self.enrollment.clear()
        self.enrollment.append(feature)
        self.enrollment_at = timestamp
        if len(self.enrollment) < ENROLLMENT_FRAMES:
            return None

        reference = np.mean(self.enrollment, axis=0)
        self.reference = reference / np.linalg.norm(reference)
        self.enrollment.clear()
        self.last_position = (*best.center, best.size)
        self.last_feature, self.last_seen = feature, timestamp
        return pose

    def _distance(self, face):
        x, y = face.center
        last_x, last_y, last_size = self.last_position
        scale = face.size / last_size
        return hypot(x - last_x, y - last_y) / last_size + abs(log2(scale))

    def update(self, frame, result, timestamp, *, border=(0, 0)):
        """Return a pose only when its face matches the player enrolled at startup."""
        height, width = frame.shape[:2]
        faces = list(visible_faces(result, width, height, border))
        if self.reference is None:
            return self._enroll(frame, faces, timestamp)

        matches = []
        for face in faces:
            pose = player_pose(face.matrix, self.mirrored_camera)
            if pose is None:
                continue
            feature = self._describe(frame, face)
            if feature is None:
                continue
            likeness = feature @ self.reference
            view_match = max((feature @ view for view in self.views), default=0.0)
            known_view = max(likeness, view_match)
            recent_match = feature @ self.last_feature
            distance = self._distance(face)
            # A different angle can look unlike the first frame even while the player
            # moves smoothly. Use the previous view only while position and time agree.
            elapsed = timestamp - self.last_seen
            continuing = (
                elapsed <= CONTINUATION_WINDOW and distance < 0.40
                and likeness >= MIN_REFERENCE_SIMILARITY and recent_match >= RECENT_MATCH
            )
            # After a short dropout, allow a single nearby face to match the last
            # accepted angle when both appearance checks still agree.
            reacquiring = (
                len(faces) == 1 and elapsed <= REACQUISITION_WINDOW and distance < 0.28
                and likeness >= 0.50 and recent_match >= 0.70
            )
            same_face = continuing or reacquiring
            if known_view >= REFERENCE_MATCH or same_face:
                score = max(known_view, recent_match if same_face else 0.0) - min(distance, 1) * 0.20
                learn_view = continuing and recent_match >= 0.65 and likeness >= 0.48 and known_view < 0.88
                matches.append((score, face, feature, pose, learn_view))

        matches.sort(key=lambda match: match[0], reverse=True)
        if not matches or (len(matches) > 1 and matches[0][0] - matches[1][0] < MATCH_MARGIN):
            return None
        _, face, feature, pose, learn_view = matches[0]
        # Keep a few distinct views for re-entry. Build them only from a single
        # confident continuation that also resembles the original player.
        if len(matches) == 1 and learn_view:
            self.views.append(feature)
        self.last_feature = feature
        self.last_position = (*face.center, face.size)
        self.last_seen = timestamp
        return pose
