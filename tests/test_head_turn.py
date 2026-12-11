from unittest import TestCase

from head_turn import DEFAULT_TURN_DEGREES, HeadPose, HeadTurnDetector


class HeadTurnRecoveryTests(TestCase):
    def setUp(self):
        self.detector = HeadTurnDetector(DEFAULT_TURN_DEGREES)
        for i in range(7):
            self.detector.update(HeadPose(0, 0), i * 0.033)
        self.assertFalse(self.detector.needs_center)

    def test_recovery_with_a_slight_head_tilt_can_turn_either_way(self):
        detector = self.detector
        center = detector.center
        self.assertIsNone(detector.update(HeadPose(4, -3), .23))
        self.assertIsNone(detector.update(None, .80))
        self.assertIsNone(detector.pose)
        self.assertFalse(detector.needs_center)
        self.assertIsNone(detector.update(HeadPose(3, -5), .83))
        self.assertEqual(detector.update(HeadPose(15, -5), .87), "Right")
        self.assertIsNone(detector.update(HeadPose(2, -5), .91))
        self.assertEqual(detector.update(HeadPose(-16, -5), .95), "Left")
        self.assertIs(detector.center, center)

    def test_returning_mid_turn_keeps_the_other_axis_available(self):
        detector = self.detector
        self.assertIsNone(detector.update(None, .80))
        self.assertIsNone(detector.update(HeadPose(17, 0), .84))
        self.assertIsNone(detector.update(HeadPose(18, 0), .88))
        self.assertEqual(detector.update(HeadPose(18, 13), .92), "Up")
        self.assertIsNone(detector.update(HeadPose(18, 1), .96))
        self.assertEqual(detector.update(HeadPose(18, -12), 1.00), "Down")
        self.assertIsNone(detector.update(HeadPose(3, 0), 1.04))
        self.assertEqual(detector.update(HeadPose(18, 0), 1.08), "Right")

    def test_brief_dropout_does_not_repeat_a_held_direction(self):
        detector = self.detector
        self.assertEqual(detector.update(HeadPose(16, 0), .231), "Right")
        self.assertIsNone(detector.update(None, .32))
        self.assertIsNone(detector.update(HeadPose(17, 0), .38))
        self.assertIsNone(detector.update(HeadPose(3, 0), .42))
        self.assertEqual(detector.update(HeadPose(18, 0), .46), "Right")

    def test_small_deliberate_turns_pass_after_neutral_jitter(self):
        detector = self.detector
        self.assertIsNone(detector.update(HeadPose(2, 0), .232))
        self.assertIsNone(detector.update(HeadPose(-3, 0), .266))
        self.assertEqual(detector.update(HeadPose(-11, 0), .30), "Left")
        self.assertIsNone(detector.update(HeadPose(1, 0), .333))
        self.assertEqual(detector.update(HeadPose(11, 0), .366), "Right")
