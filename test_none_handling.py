"""Test the None handling bug in _distance_2d"""
import main
import math

class FakeLandmark:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

print("Testing _distance_2d None handling:")
print("=" * 50)

# Test 1: One coordinate is None
a = FakeLandmark(None, 0.5, 0.0)
b = FakeLandmark(0.5, 0.5, 0.0)
print(f"\nTest 1: a.x=None, b.x=0.5")
try:
    result = main._distance_2d(a, b)
    print(f"  Result: {result}")
    print(f"  ✓ Function returned (no crash)")
except Exception as e:
    print(f"  ✗ Exception: {type(e).__name__}: {e}")

# Test 2: What the None check actually does
print(f"\nTest 2: Analyzing the None check")
print(f"  Code: if None in (a.x, a.y, b.x, b.y):")
a = FakeLandmark(None, 0.5, 0.0)
b = FakeLandmark(0.5, 0.5, 0.0)
values = (a.x, a.y, b.x, b.y)
print(f"  Values: {values}")
print(f"  None in values: {None in values}")
print(f"  ✓ Check catches None values")

# Test 3: But what happens with the math.hypot call?
print(f"\nTest 3: What if None check is removed?")
try:
    # Simulate what would happen without the None check
    result = math.hypot(None - 0.5, 0.5 - 0.5)
    print(f"  Result: {result}")
except TypeError as e:
    print(f"  ✗ TypeError: {e}")
    print(f"  This is why the None check is essential!")

# Test 4: Edge case - what if coordinates are very large?
print(f"\nTest 4: Very large coordinates")
a = FakeLandmark(1e10, 1e10, 0.0)
b = FakeLandmark(0.0, 0.0, 0.0)
result = main._distance_2d(a, b)
print(f"  Distance with huge coords: {result}")
print(f"  ✓ Handles large numbers")

# Test 5: Edge case - what if coordinates are NaN?
print(f"\nTest 5: NaN coordinates")
a = FakeLandmark(float('nan'), 0.5, 0.0)
b = FakeLandmark(0.5, 0.5, 0.0)
result = main._distance_2d(a, b)
print(f"  Distance with NaN: {result}")
print(f"  ⚠ NaN propagates through calculation")
print(f"  Code does NOT check for NaN (only None)")

# Test 6: Edge case - infinity
print(f"\nTest 6: Infinity coordinates")
a = FakeLandmark(float('inf'), 0.5, 0.0)
b = FakeLandmark(0.5, 0.5, 0.0)
result = main._distance_2d(a, b)
print(f"  Distance with inf: {result}")
print(f"  ⚠ Infinity propagates through calculation")

print("\n" + "=" * 50)
print("Summary: The None check works correctly, but NaN and")
print("infinity are not handled. These are unlikely in normal")
print("MediaPipe output but could cause issues if data is corrupted.")
