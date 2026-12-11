from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call

import numpy as np

from face_detection import FaceDetector
from face_tracking import pixel_points
from head_turn import HeadPose


class FaceDetectionTests(TestCase):
    def setUp(self):
        self.search = Mock()
        self.track = Mock()
        self.detector = FaceDetector(self.search, self.track, False, False)
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.face = SimpleNamespace(face_landmarks=[object()])
        self.pose = HeadPose(0, 0)
        self.player = Mock(reference=object(), last_position=(320, 240, 150), last_seen=1.0)
        self.detector.player = self.player
        self.search.detect.return_value = self.face
        self.track.detect_for_video.return_value = self.face

    def test_fast_track_checks_identity_and_falls_back_on_the_same_frame(self):
        self.detector.last_search = 1.0
        self.player.update.side_effect = [None, self.pose]

        self.assertEqual(self.detector.update(self.frame, 1.1), self.pose)

        self.track.detect_for_video.assert_called_once()
        self.search.detect.assert_called_once()
        self.assertEqual(self.player.update.call_args_list, [
            call(self.frame, self.face, 1.1, continuity_only=True),
            call(self.frame, self.face, 1.1),
        ])

    def test_multiple_faces_keep_detection_on_the_full_frame(self):
        self.search.detect.return_value = SimpleNamespace(face_landmarks=[object(), object()])
        self.detector.update(self.frame, 1.0)
        self.detector.update(self.frame, 1.04)

        self.track.detect_for_video.assert_not_called()
        self.assertEqual(self.search.detect.call_count, 2)

    def test_edge_retry_preserves_original_camera_coordinates(self):
        empty = SimpleNamespace(face_landmarks=[])
        self.search.detect.side_effect = [empty, self.face, empty]
        self.player.update.side_effect = [None, self.pose, None]
        self.detector.update(self.frame, 1.0)
        self.detector.track_after = 2.0
        self.detector.update(self.frame, 1.04)

        self.assertEqual(self.search.detect.call_count, 3)
        self.assertEqual(self.player.update.call_args_list[1].kwargs["border"], (32, 24))
        self.assertNotIn("border", self.player.update.call_args_list[2].kwargs)
        landmark = SimpleNamespace(x=(40 + 32) / 704, y=(120 + 24) / 528)
        np.testing.assert_allclose(pixel_points([landmark], [0], 640, 480, (32, 24)), [[40, 120]])

    def test_motion_checks_compare_against_the_last_inference(self):
        self.detector.last_search = 1.0
        self.assertFalse(self.detector.unchanged(self.frame, 1.0))
        self.assertTrue(self.detector.unchanged(self.frame + 1, 1.02))
        self.assertFalse(self.detector.unchanged(self.frame + 2, 1.04))

        self.player.last_seen = 1.04
        self.assertFalse(self.detector.unchanged(self.frame + 2, 1.14))
