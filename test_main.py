import unittest
from unittest.mock import patch

import numpy as np

import main


class FakeCapture:
    def __init__(self, opened: bool = True, frame=None) -> None:
        self._opened = opened
        self._frame = frame if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        return True, self._frame

    def release(self) -> None:
        self.released = True


class FakeLandmark:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


class FakeHandLandmarks:
    def __init__(self) -> None:
        self.landmark = [FakeLandmark(0.1, 0.2, -0.01 * idx) for idx in range(21)]


class FakeResult:
    def __init__(self) -> None:
        self.multi_hand_landmarks = [FakeHandLandmarks()]
        self.multi_handedness = [FakeHandedness("Left")]


class FakeClassification:
    def __init__(self, label: str) -> None:
        self.label = label


class FakeHandedness:
    def __init__(self, label: str) -> None:
        self.classification = [FakeClassification(label)]


class FakeHands:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def process(self, frame):
        return FakeResult()


class MainTests(unittest.TestCase):
    @staticmethod
    def _make_gesture_hand(
        thumb: bool,
        index: bool,
        middle: bool,
        ring: bool,
        pinky: bool,
        hand_label: str = "Left",
        thumb_direction: int = 1,
    ):
        landmarks = [FakeLandmark(0.5, 0.5, 0.0) for _ in range(21)]

        landmarks[0].x, landmarks[0].y = 0.5, 0.75
        landmarks[17].x, landmarks[17].y = 0.40, 0.65
        landmarks[2].x, landmarks[2].y = 0.45, 0.58

        if thumb:
            if hand_label == "Right":
                if thumb_direction > 0:
                    landmarks[3].x, landmarks[3].y = 0.38, 0.53
                    landmarks[4].x, landmarks[4].y = 0.27, 0.48
                else:
                    landmarks[3].x, landmarks[3].y = 0.52, 0.53
                    landmarks[4].x, landmarks[4].y = 0.63, 0.48
            else:
                if thumb_direction > 0:
                    landmarks[3].x, landmarks[3].y = 0.52, 0.53
                    landmarks[4].x, landmarks[4].y = 0.63, 0.48
                else:
                    landmarks[3].x, landmarks[3].y = 0.38, 0.53
                    landmarks[4].x, landmarks[4].y = 0.27, 0.48
        else:
            landmarks[3].x, landmarks[3].y = 0.47, 0.52
            landmarks[4].x, landmarks[4].y = (0.52, 0.60)
        landmarks[5].x = 0.55

        def set_finger(extended: bool, tip_idx: int, pip_idx: int, mcp_idx: int, x_pos: float) -> None:
            landmarks[mcp_idx].x = x_pos
            landmarks[pip_idx].x = x_pos
            landmarks[tip_idx].x = x_pos
            landmarks[mcp_idx].y = 0.65
            landmarks[pip_idx].y = 0.5
            landmarks[tip_idx].y = 0.3 if extended else 0.6

        set_finger(index, 8, 6, 5, 0.56)
        set_finger(middle, 12, 10, 9, 0.52)
        set_finger(ring, 16, 14, 13, 0.48)
        set_finger(pinky, 20, 18, 17, 0.44)

        class Hand:
            def __init__(self, lm):
                self.landmark = lm

        return Hand(landmarks)

    def test_raises_when_webcam_cannot_open(self):
        with patch("main.cv2.VideoCapture", return_value=FakeCapture(opened=False)):
            with self.assertRaises(RuntimeError):
                main.main()

    def test_draws_landmark_indexes_and_handedness(self):
        fake_cap = FakeCapture(opened=True)

        with (
            patch("main.cv2.VideoCapture", return_value=fake_cap),
            patch("main.mp.solutions.hands.Hands", return_value=FakeHands()),
            patch("main.mp.solutions.hands.HAND_CONNECTIONS", new=[]),
            patch("main.mp.solutions.drawing_utils.draw_landmarks"),
            patch("main.mp.solutions.drawing_styles.get_default_hand_landmarks_style", return_value=None),
            patch("main.mp.solutions.drawing_styles.get_default_hand_connections_style", return_value=None),
            patch("main.cv2.flip", side_effect=lambda frame, _: frame),
            patch("main.cv2.cvtColor", side_effect=lambda frame, _: frame),
            patch("main.cv2.imshow"),
            patch("main.cv2.destroyAllWindows"),
            patch("main.cv2.waitKey", return_value=27),
            patch("main.cv2.putText") as mock_put_text,
        ):
            main.main()

        labels = [call.args[1] for call in mock_put_text.call_args_list]
        self.assertIn("0", labels)
        self.assertIn("20", labels)
        self.assertIn("Left", labels)
        self.assertTrue(fake_cap.released)

    def test_detect_digit_mapping(self):
        cases = [
            ((False, True, False, False, False), "1"),
            ((False, True, True, False, False), "2"),
            ((False, True, True, True, False), "3"),
            ((False, True, True, True, True), "4"),
            ((True, True, True, True, True), "5"),
            ((True, False, False, False, True), "6"),
            ((True, True, False, False, False), "7"),
            ((True, True, True, False, False), "8"),
            ((True, True, True, True, False), "9"),
            ((False, False, False, False, False), "0"),
        ]

        for fingers, expected in cases:
            with self.subTest(fingers=fingers, expected=expected):
                hand = self._make_gesture_hand(*fingers, hand_label="Left")
                digit = main._detect_digit_from_hand(hand, "Left")
                self.assertEqual(digit, expected)

    def test_detect_digit_mapping_with_flipped_hand_surface(self):
        hand = self._make_gesture_hand(True, True, False, False, False, hand_label="Left")
        hand.landmark[8].y = 0.28
        hand.landmark[6].y = 0.52
        digit = main._detect_digit_from_hand(hand, "Left")
        self.assertEqual(digit, "7")

    def test_right_hand_2_3_4_not_misclassified(self):
        right_cases = [
            ((False, True, True, False, False), "2"),
            ((False, True, True, True, False), "3"),
            ((False, True, True, True, True), "4"),
        ]
        for fingers, expected in right_cases:
            with self.subTest(fingers=fingers, expected=expected):
                hand = self._make_gesture_hand(*fingers, hand_label="Right")
                digit = main._detect_digit_from_hand(hand, "Right")
                self.assertEqual(digit, expected)


if __name__ == "__main__":
    unittest.main()
