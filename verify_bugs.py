"""Verification script to demonstrate the bugs found"""

# Bug #1: Tuple assignment in test_main.py line 98
print("=== Bug #1: Tuple assignment ===")
class FakeLandmark:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

landmark = FakeLandmark(0.0, 0.0, 0.0)
try:
    # This is what line 98 does - WRONG
    landmark.x, landmark.y = (0.52, 0.60)
    print(f"After tuple assignment: x={landmark.x}, y={landmark.y}")
    print(f"Type of x: {type(landmark.x)}")
    print(f"Type of y: {type(landmark.y)}")
except ValueError as e:
    print(f"Error: {e}")

# Show correct way
landmark2 = FakeLandmark(0.0, 0.0, 0.0)
landmark2.x, landmark2.y = 0.52, 0.60
print(f"\nCorrect assignment: x={landmark2.x}, y={landmark2.y}")
print(f"Type of x: {type(landmark2.x)}")
print(f"Type of y: {type(landmark2.y)}")

# Bug #7: Float equality check with zero
print("\n=== Bug #7: Float equality check ===")
import math

def angle_with_exact_zero_check(ba_len, bc_len):
    if ba_len == 0 or bc_len == 0:
        return 0.0
    return ba_len / bc_len

def angle_with_epsilon_check(ba_len, bc_len):
    epsilon = 1e-9
    if ba_len < epsilon or bc_len < epsilon:
        return 0.0
    return ba_len / bc_len

# Very small but non-zero value
tiny = 1e-15
print(f"Testing with tiny={tiny}")
print(f"Exact zero check (tiny == 0): {tiny == 0}")
print(f"Epsilon check (tiny < 1e-9): {tiny < 1e-9}")

# This could cause issues
very_small = 1e-200
print(f"\nTesting with very_small={very_small}")
print(f"Exact zero check (very_small == 0): {very_small == 0}")
print(f"Division result: {1.0 / very_small if very_small != 0 else 'would be infinity'}")

print("\n=== Verification complete ===")
