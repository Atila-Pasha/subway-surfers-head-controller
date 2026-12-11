"""Find the player with MediaPipe and track them between full searches."""

from contextlib import contextmanager

import cv2
import mediapipe as mp
import numpy as np

from face_tracking import PlayerTracker

LOW_LIGHT_LUT = np.rint((np.arange(256, dtype=np.float32) / 255) ** 0.65 * 255).astype(np.uint8)
FULL_SEARCH_INTERVAL = 0.40
TRACKING_RETRY_INTERVAL = 0.30
EDGE_RETRY_INTERVAL = 0.24
MOTION_SAMPLE_INTERVAL = 0.085
MOTION_WIDTH = 96
MOTION_HEIGHT = 72


def prepare_face_image(frame, contrast):
    if contrast is None:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Sample the center so a bright background has less influence on exposure correction.
    height, width = frame.shape[:2]
    sample = frame[height // 4:height - height // 4:16, width // 4:width - width // 4:16]
    low, middle, high = np.percentile(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY), (10, 50, 90))
    strength = min(0.65, max(0.0, (85 - middle) / 85, (65 - (high - low)) / 100))
    if not strength:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lightness = ycc[:, :, 0]
    if high < 55:
        lightness = cv2.LUT(lightness, LOW_LIGHT_LUT)
    boosted = contrast.apply(lightness)
    ycc[:, :, 0] = cv2.addWeighted(lightness, 1 - strength, boosted, strength, 0)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def make_landmarker(model, mode, num_faces):
    vision = mp.tasks.vision
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mode,
        num_faces=num_faces,
        # Full searches can propose dim and clipped faces. The player's appearance
        # and pose still have to pass the same checks before controls are enabled.
        min_face_detection_confidence=0.36 if num_faces > 1 else 0.50,
        min_face_presence_confidence=0.45 if num_faces > 1 else 0.50,
        output_facial_transformation_matrixes=True,
    ))


@contextmanager
def open_face_detector(model, mirrored_camera, use_color_filter):
    mode = mp.tasks.vision.RunningMode
    with make_landmarker(model, mode.IMAGE, 2) as search, make_landmarker(model, mode.VIDEO, 1) as track:
        yield FaceDetector(search, track, mirrored_camera, use_color_filter)


class FaceDetector:
    def __init__(self, search, track, mirrored_camera, use_color_filter):
        self.search = search
        self.track = track
        self.player = PlayerTracker(mirrored_camera)
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if use_color_filter else None
        self.last_search = float("-inf")
        self.track_after = 0.0
        self.edge_search_after = 0.0
        self.motion_reference = None
        self.motion_checked_at = float("-inf")

    def unchanged(self, frame, captured):
        # Compare with the last inference frame so small movements accumulate.
        thumb = cv2.resize(frame, (MOTION_WIDTH, MOTION_HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        if (
            self.motion_reference is not None
            and self.player.last_seen == self.motion_checked_at
            and captured - self.motion_checked_at < MOTION_SAMPLE_INTERVAL
            and captured - self.last_search < FULL_SEARCH_INTERVAL
        ):
            delta = cv2.absdiff(gray, self.motion_reference)
            x, y, size = self.player.last_position
            height, width = frame.shape[:2]
            left = max(0, int((x - size / 2) * MOTION_WIDTH / width))
            right = min(MOTION_WIDTH, int((x + size / 2) * MOTION_WIDTH / width + 1))
            top = max(0, int((y - size / 2) * MOTION_HEIGHT / height))
            bottom = min(MOTION_HEIGHT, int((y + size / 2) * MOTION_HEIGHT / height + 1))
            face_delta = delta[top:bottom, left:right]
            if face_delta.size and cv2.mean(delta)[0] < 1.5 and cv2.mean(face_delta)[0] < 1.7:
                return True
        self.motion_reference = gray
        self.motion_checked_at = captured
        return False

    def update(self, frame, captured):
        rgb = prepare_face_image(frame, self.contrast)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if (
            self.player.reference is not None and captured >= self.track_after
            and captured - self.last_search < FULL_SEARCH_INTERVAL
        ):
            landmarks = self.track.detect_for_video(image, int(captured * 1000))
            pose = self.player.update(frame, landmarks, captured, continuity_only=True)
            if pose is not None:
                return pose
            self.track_after = captured + TRACKING_RETRY_INTERVAL

        self.last_search = captured
        landmarks = self.search.detect(image)
        pose = self.player.update(frame, landmarks, captured)
        if len(landmarks.face_landmarks) > 1:
            self.track_after = captured + TRACKING_RETRY_INTERVAL
            return pose
        if pose is not None or self.player.reference is None or captured < self.edge_search_after:
            return pose

        # Give a clipped face context on a limited retry. Match descriptors in the
        # original camera coordinates against the same locked player.
        self.edge_search_after = captured + EDGE_RETRY_INTERVAL
        height, width = frame.shape[:2]
        pad_x, pad_y = max(1, width // 20), max(1, height // 20)
        padded = cv2.copyMakeBorder(
            rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(96, 96, 96),
        )
        landmarks = self.search.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=padded))
        if len(landmarks.face_landmarks) > 1:
            self.track_after = captured + TRACKING_RETRY_INTERVAL
        return self.player.update(frame, landmarks, captured, border=(pad_x, pad_y))
