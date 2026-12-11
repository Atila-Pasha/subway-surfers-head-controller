from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np

from face_detection import FaceDetector
from face_tracking import PlayerTracker, pixel_points
from head_turn import HeadPose


class FaceDetectionTests(TestCase):
    def setUp(self):
        self.search = Mock()
        self.track = Mock()
        self.detector = FaceDetector(self.track, self.search, False, False)
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.face = SimpleNamespace(face_landmarks=[object()])
        self.pose = HeadPose(0, 0)
        self.player = Mock(reference=object(), last_position=(320, 240, 150), last_seen=1.0)
        self.detector.player = self.player
        self.search.detect.return_value = self.face
        self.track.detect_for_video.return_value = self.face

    def test_consecutive_frames_use_the_same_video_tracker(self):
        self.player.update.return_value = self.pose
        self.detector.update(self.frame, 1.0)
        self.detector.update(self.frame, 1.03)

        self.assertEqual(self.track.detect_for_video.call_count, 2)
        self.search.detect.assert_not_called()
        self.assertEqual(self.player.update.call_args_list, [
            call(self.frame, self.face, 1.0),
            call(self.frame, self.face, 1.03),
        ])

    def test_ambiguous_faces_are_not_retried_with_a_border(self):
        self.track.detect_for_video.return_value = SimpleNamespace(face_landmarks=[object(), object()])
        self.player.update.return_value = None

        self.assertIsNone(self.detector.update(self.frame, 1.0))
        self.search.detect.assert_not_called()

    def test_edge_retry_preserves_original_camera_coordinates(self):
        empty = SimpleNamespace(face_landmarks=[])
        self.track.detect_for_video.return_value = empty
        self.search.detect.return_value = self.face
        self.player.update.side_effect = [None, self.pose, None]
        self.detector.update(self.frame, 1.0)
        self.detector.update(self.frame, 1.04)

        self.assertEqual(self.track.detect_for_video.call_count, 2)
        self.search.detect.assert_called_once()
        self.assertEqual(self.player.update.call_args_list[1].kwargs["border"], (32, 24))
        self.assertNotIn("border", self.player.update.call_args_list[2].kwargs)
        landmark = SimpleNamespace(x=(40 + 32) / 704, y=(120 + 24) / 528)
        np.testing.assert_allclose(pixel_points([landmark], [0], 640, 480, (32, 24)), [[40, 120]])


class PlayerReacquisitionTests(TestCase):
    def test_short_gap_allows_a_nearby_match_at_a_different_angle(self):
        tracker = PlayerTracker(False)
        tracker.reference = np.array([1.0, 0.0, 0.0])
        tracker.last_feature = np.array([0.6, 0.8, 0.0])
        tracker.last_seen = 1.0
        tracker.last_position = (320, 240, 150)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        nearby = SimpleNamespace(center=(324, 240), size=148, matrix=np.eye(4))
        far = SimpleNamespace(center=(470, 240), size=148, matrix=np.eye(4))
        turned_feature = np.array([0.6, 0.72, np.sqrt(1 - 0.6**2 - 0.72**2)])
        with (
            patch.object(tracker, "_describe", return_value=turned_feature),
            patch("face_tracking.visible_faces", return_value=[nearby, far]) as visible,
        ):
            self.assertIsNone(tracker.update(frame, None, 1.5))
            visible.return_value = [far]
            self.assertIsNone(tracker.update(frame, None, 1.5))
            visible.return_value = [nearby]
            self.assertIsNotNone(tracker.update(frame, None, 1.5))
            self.assertIsNone(tracker.update(frame, None, 2.4))
        self.assertEqual(tracker.last_seen, 1.5)
