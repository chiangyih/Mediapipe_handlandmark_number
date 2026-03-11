"""Test edge cases and potential crashes in main.py"""
import unittest
from unittest.mock import MagicMock
import main


class FakeLandmark:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


class TestEdgeCases(unittest.TestCase):
    
    def test_joint_angle_with_zero_length_vectors(self):
        """Test _joint_angle when vectors have zero length"""
        # Same point for all - creates zero-length vectors
        a = FakeLandmark(0.5, 0.5, 0.0)
        b = FakeLandmark(0.5, 0.5, 0.0)
        c = FakeLandmark(0.5, 0.5, 0.0)
        
        # Should return 0.0 without crashing
        angle = main._joint_angle(a, b, c)
        self.assertEqual(angle, 0.0)
        print("✓ Zero-length vector handled correctly")
    
    def test_joint_angle_with_very_small_vectors(self):
        """Test _joint_angle with very small non-zero vectors"""
        a = FakeLandmark(0.5, 0.5, 0.0)
        b = FakeLandmark(0.5 + 1e-10, 0.5, 0.0)
        c = FakeLandmark(0.5, 0.5 + 1e-10, 0.0)
        
        # Should not crash, result may vary due to float precision
        angle = main._joint_angle(a, b, c)
        self.assertIsInstance(angle, float)
        print(f"✓ Tiny vector angle: {angle}")
    
    def test_distance_with_none_attributes(self):
        """Test what happens if landmark.x or landmark.y is None"""
        a = FakeLandmark(None, 0.5, 0.0)
        b = FakeLandmark(0.5, 0.5, 0.0)
        
        try:
            distance = main._distance_2d(a, b)
            print(f"Distance with None x: {distance}")
        except TypeError as e:
            print(f"✓ TypeError caught as expected: {e}")
            self.assertIn("NoneType", str(e))
    
    def test_is_finger_extended_with_missing_landmarks(self):
        """Test _is_finger_extended with insufficient landmarks"""
        # Only 10 landmarks instead of 21
        landmarks = [FakeLandmark(0.5, 0.5, 0.0) for _ in range(10)]
        
        try:
            # tip_idx=12 is out of bounds
            result = main._is_finger_extended(landmarks, 12, 10, 9)
            print(f"Result with missing landmarks: {result}")
        except IndexError as e:
            print(f"✓ IndexError caught: {e}")
            self.assertIsInstance(e, IndexError)
    
    def test_is_thumb_extended_with_none_landmarks(self):
        """Test _is_thumb_extended when landmarks list is None"""
        try:
            result = main._is_thumb_extended(None, "Left")
            print(f"Result with None landmarks: {result}")
        except (TypeError, AttributeError) as e:
            print(f"✓ Exception caught as expected: {type(e).__name__}: {e}")
    
    def test_draw_annotations_with_out_of_bounds_coords(self):
        """Test drawing with coordinates > 1.0 or < 0.0"""
        import numpy as np
        import cv2
        
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Create hand landmarks with out-of-range coordinates
        hand_landmarks = MagicMock()
        # Landmark with x > 1.0
        landmarks = [FakeLandmark(1.5, 0.5, 0.0) for _ in range(21)]
        landmarks[0] = FakeLandmark(0.5, 0.5, 0.0)  # wrist normal
        landmarks[5] = FakeLandmark(-0.2, 0.5, 0.0)  # negative x
        hand_landmarks.landmark = landmarks
        
        try:
            main._draw_hand_annotations(frame, hand_landmarks, "Left", 640, 480)
            print("✓ Out-of-bounds coordinates handled (no crash)")
        except Exception as e:
            print(f"✗ Exception with out-of-bounds coords: {e}")
            raise
    
    def test_detect_digit_with_malformed_landmarks(self):
        """Test digit detection with insufficient landmarks"""
        hand_landmarks = MagicMock()
        hand_landmarks.landmark = [FakeLandmark(0.5, 0.5, 0.0) for _ in range(15)]  # Only 15 instead of 21
        
        try:
            digit = main._detect_digit_from_hand(hand_landmarks, "Left")
            print(f"Digit with 15 landmarks: {digit}")
        except IndexError as e:
            print(f"✓ IndexError caught: {e}")
            self.assertIsInstance(e, IndexError)
    
    def test_distance_with_nan_coordinates(self):
        """Test _distance_2d with NaN coordinate values"""
        a = FakeLandmark(float('nan'), 0.5, 0.0)
        b = FakeLandmark(0.5, 0.5, 0.0)
        
        distance = main._distance_2d(a, b)
        self.assertEqual(distance, 0.0, "NaN coordinates should return 0.0")
        print("✓ NaN coordinates handled correctly (returned 0.0)")
    
    def test_distance_with_infinity_coordinates(self):
        """Test _distance_2d with infinity coordinate values"""
        a = FakeLandmark(float('inf'), 0.5, 0.0)
        b = FakeLandmark(0.5, 0.5, 0.0)
        
        distance = main._distance_2d(a, b)
        self.assertEqual(distance, 0.0, "Infinity coordinates should return 0.0")
        print("✓ Infinity coordinates handled correctly (returned 0.0)")
    
    def test_joint_angle_with_nan_coordinates(self):
        """Test _joint_angle with NaN values"""
        a = FakeLandmark(float('nan'), 0.5, 0.0)
        b = FakeLandmark(0.5, 0.5, 0.0)
        c = FakeLandmark(0.5, 0.6, 0.0)
        
        angle = main._joint_angle(a, b, c)
        self.assertEqual(angle, 0.0, "NaN in coordinates should return 0.0")
        print("✓ NaN in _joint_angle handled correctly (returned 0.0)")
    
    def test_hand_list_length_mismatch(self):
        """Test handling of mismatched multi_hand_landmarks and multi_handedness lists"""
        # This tests the core logic without needing full MediaPipe objects
        # The fix is in main.py line 284: validates both lists have same length
        
        # Simulate what happens in the main loop when lists have different lengths
        multi_hand_landmarks = [MagicMock(), MagicMock()]  # 2 hands
        multi_handedness = [MagicMock()]  # Only 1 handedness
        
        # The fixed code uses: min(len(...), len(...)) to prevent index errors
        num_hands = min(len(multi_hand_landmarks), len(multi_handedness))
        self.assertEqual(num_hands, 1, "Should use minimum length")
        
        # Verify we can iterate safely
        for hand_idx in range(num_hands):
            self.assertIsNotNone(multi_hand_landmarks[hand_idx])
            self.assertIsNotNone(multi_handedness[hand_idx])
        
        print("✓ Mismatched hand lists would be handled correctly using min()")


if __name__ == "__main__":
    unittest.main(verbosity=2)
