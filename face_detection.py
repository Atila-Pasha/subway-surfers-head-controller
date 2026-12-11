"""Track the player with MediaPipe and retry missed faces near the image edge."""

from contextlib import contextmanager

import cv2
import mediapipe as mp
import numpy as np

from face_tracking import PlayerTracker

LOW_LIGHT_LUT = np.rint((np.arange(256, dtype=np.float32) / 255) ** 0.65 * 255).astype(np.uint8)
EDGE_RETRY_INTERVAL = 0.24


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


def make_landmarker(model, mode, *, edge_search=False):
    vision = mp.tasks.vision
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mode,
        num_faces=2,
        # Only the edge retry uses relaxed thresholds; the player lock still
        # checks appearance and pose before accepting a result.
        min_face_detection_confidence=0.36 if edge_search else 0.50,
        min_face_presence_confidence=0.45 if edge_search else 0.50,
        output_facial_transformation_matrixes=True,
    ))


@contextmanager
def open_face_detector(model, mirrored_camera, use_color_filter):
    mode = mp.tasks.vision.RunningMode
    with (
        make_landmarker(model, mode.VIDEO) as track,
        make_landmarker(model, mode.IMAGE, edge_search=True) as search,
    ):
        yield FaceDetector(track, search, mirrored_camera, use_color_filter)


class FaceDetector:
    def __init__(self, track, search, mirrored_camera, use_color_filter):
        self.search = search
        self.track = track
        self.player = PlayerTracker(mirrored_camera)
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if use_color_filter else None
        self.edge_search_after = 0.0

    def update(self, frame, captured):
        rgb = prepare_face_image(frame, self.contrast)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        landmarks = self.track.detect_for_video(image, int(captured * 1000))
        pose = self.player.update(frame, landmarks, captured)
        if (
            pose is not None or self.player.reference is None or captured < self.edge_search_after
            or len(landmarks.face_landmarks) > 1
        ):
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
        return self.player.update(frame, landmarks, captured, border=(pad_x, pad_y))
