"""Test to verify resource cleanup bug in main.py"""
import unittest
from unittest.mock import patch, MagicMock
import main


class FakeCapture:
    def __init__(self):
        self.released = False
        self._call_count = 0
    
    def isOpened(self):
        return True
    
    def read(self):
        self._call_count += 1
        import numpy as np
        return True, np.zeros((480, 640, 3), dtype=np.uint8)
    
    def release(self):
        self.released = True


class TestResourceCleanup(unittest.TestCase):
    def test_resource_released_when_app_exits(self):
        """Verify that cap.release() IS called in finally block when main() exits"""
        fake_cap = FakeCapture()
        
        with (
            patch("main.cv2.VideoCapture", return_value=fake_cap),
            patch("main.mp.solutions.hands.Hands") as mock_hands,
            patch("main.cv2.flip", side_effect=lambda f, _: f),
            patch("main.cv2.cvtColor", side_effect=lambda f, _: f),
            patch("main.cv2.imshow"),
            patch("main.cv2.waitKey") as mock_waitkey,
            patch("main.cv2.destroyAllWindows"),
        ):
            # Mock the context manager
            mock_hands_instance = MagicMock()
            mock_hands_instance.process.return_value.multi_hand_landmarks = None
            mock_hands_instance.process.return_value.multi_handedness = None
            mock_hands.return_value.__enter__.return_value = mock_hands_instance
            mock_hands.return_value.__exit__.return_value = False
            
            # Return ESC (27) after 5 calls to exit the loop
            mock_waitkey.side_effect = [0] * 5 + [27]
            
            main.main()
            
            # cap.release() should be called because of try-finally guard
            print(f"Was cap.released called? {fake_cap.released}")
            self.assertTrue(fake_cap.released, "cap.release() should be called when main() exits")


if __name__ == "__main__":
    unittest.main()
