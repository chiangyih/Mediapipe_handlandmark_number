import ctypes # 為了了處理 Windows 短路徑問題
from ctypes import wintypes # 為了了處理 Windows 短路徑問題
from contextlib import contextmanager # 為了了實現 suppress_native_stderr 的上下文管理器
import importlib # 為了了動態載入 mediapipe 模組
import importlib.util # 為了了檢查 mediapipe 模組的安裝位置
import math 
import numpy as np
import os
from pathlib import Path
import shutil # 為了了複製 mediapipe 模組到臨時目錄
import sys
import tempfile # 為了了創建臨時目錄來存放 mediapipe 模組的 ASCII 版本
import warnings # 為了了過濾掉不必要的警告訊息

import cv2


os.environ.setdefault("GLOG_minloglevel", "3") # 為了了抑制 mediapipe 的 INFO 日誌
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3") # 為了了抑制 TensorFlow 的 INFO 和 WARNING 日誌
os.environ.setdefault("ABSL_LOGGING_MIN_LOG_LEVEL", "2") # 為了了抑制 absl 的 INFO 和 WARNING 日誌
warnings.filterwarnings(
    "ignore",
    message=r"SymbolDatabase\.GetPrototype\(\) is deprecated\..*",
    category=UserWarning,
)


def _mediapipe_mirror_complete(mirror_package_dir: Path) -> bool: # 為了了檢查臨時目錄中的 mediapipe 模組是否完整
    required_files = [
        Path("modules") / "hand_landmark" / "hand_landmark_tracking_cpu.binarypb",
        Path("modules") / "hand_landmark" / "hand_landmark_full.tflite",
        Path("modules") / "palm_detection" / "palm_detection_full.tflite",
    ]
    return all((mirror_package_dir / rel_path).exists() for rel_path in required_files)


@contextmanager # 為了了實現 suppress_native_stderr 的上下文管理器
def _suppress_native_stderr(): # 為了了在上下文中暫時重定向 stderr 到 null，抑制來自 C++ 層的錯誤輸出
    stderr_fd = sys.stderr.fileno()
    saved_stderr_fd = os.dup(stderr_fd)
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)


def _to_windows_short_path(path: str) -> str:
    if not path or not any(ord(ch) > 127 for ch in path):
        return path

    get_short_path_name = ctypes.windll.kernel32.GetShortPathNameW
    get_short_path_name.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get_short_path_name.restype = wintypes.DWORD

    required_size = get_short_path_name(path, None, 0)
    if required_size == 0:
        return path

    buffer = ctypes.create_unicode_buffer(required_size)
    result_size = get_short_path_name(path, buffer, required_size)
    if result_size == 0:
        return path
    return buffer.value


def _load_mediapipe_ascii_safe(): # 為了了載入 mediapipe 模組，並在 Windows 上處理包含非 ASCII 字元的路徑問題
    mediapipe_spec = importlib.util.find_spec("mediapipe")
    if mediapipe_spec is None or mediapipe_spec.origin is None:
        raise RuntimeError("mediapipe is not installed.")

    package_dir = Path(mediapipe_spec.origin).resolve().parent
    if not any(ord(ch) > 127 for ch in str(package_dir)):
        return importlib.import_module("mediapipe")

    mirror_root = Path(tempfile.gettempdir()) / "mediapipe_ascii_runtime"
    mirror_package_dir = mirror_root / "mediapipe"
    if not _mediapipe_mirror_complete(mirror_package_dir):
        shutil.copytree(package_dir, mirror_package_dir, dirs_exist_ok=True)

    mirror_root_str = str(mirror_root)
    if mirror_root_str not in sys.path:
        sys.path.insert(0, mirror_root_str)

    return importlib.import_module("mediapipe")


mp = _load_mediapipe_ascii_safe()

HAND_LABEL_MAP = {"Left": "Left", "Right": "Right"} # 為了了將 mediapipe 的手部識別結果映射到更簡潔的標籤
FINGER_SPECS = {
    "index": (8, 6, 5),
    "middle": (12, 10, 9),
    "ring": (16, 14, 13),
    "pinky": (20, 18, 17),
}
DIGIT_MAPPING = { # 為了了將手指伸展狀態映射到對應的數字
    (False, True, False, False, False): "1",
    (False, True, True, False, False): "2",
    (False, True, True, True, False): "3",
    (False, True, True, True, True): "4",
    (True, True, True, True, True): "5",
    (True, False, False, False, True): "6",
    (True, True, False, False, False): "7",
    (True, True, True, False, False): "8",
    (True, True, True, True, False): "9",
    (False, False, False, False, False): "0",
}


def _ensure_mediapipe_ascii_graph_path() -> None: # 為了了確保 mediapipe 模組中的圖檔路徑使用 ASCII 字元，避免在 Windows 上因路徑問題導致模型加載失敗
    raw_graph_path = getattr(mp.solutions.hands, "_BINARYPB_FILE_PATH", "")
    if not raw_graph_path:
        return

    graph_path = Path(raw_graph_path)
    if not graph_path.is_absolute():
        graph_path = Path(mp.__file__).resolve().parent.parent / graph_path

    graph_path_str = str(graph_path)
    short_path = _to_windows_short_path(graph_path_str)
    mp.solutions.hands._BINARYPB_FILE_PATH = short_path if short_path != graph_path_str else graph_path_str


def _distance_2d(a, b) -> float: # 為了了計算兩個 2D 點之間的距離，並在遇到無效座標時返回 0
    if None in (a.x, a.y, b.x, b.y):
        return 0.0
    if not all(math.isfinite(v) for v in (a.x, a.y, b.x, b.y)):
        return 0.0
    return math.hypot(a.x - b.x, a.y - b.y)


def _joint_angle(a, b, c) -> float:
    if None in (a.x, a.y, b.x, b.y, c.x, c.y):
        return 0.0
    if not all(math.isfinite(v) for v in (a.x, a.y, b.x, b.y, c.x, c.y)):
        return 0.0
    ba_x = a.x - b.x
    ba_y = a.y - b.y
    bc_x = c.x - b.x
    bc_y = c.y - b.y
    ba_len = math.hypot(ba_x, ba_y)
    bc_len = math.hypot(bc_x, bc_y)
    if ba_len == 0 or bc_len == 0:
        return 0.0
    cos_theta = (ba_x * bc_x + ba_y * bc_y) / (ba_len * bc_len)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def _is_thumb_extended(landmarks, hand_label: str) -> bool:
    if not landmarks or len(landmarks) < 6:
        return False
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    index_mcp = landmarks[5]

    if hand_label == "Right":
        directional_open = thumb_tip.x < min(thumb_ip.x, thumb_mcp.x) - 0.005
    elif hand_label == "Left":
        directional_open = thumb_tip.x > max(thumb_ip.x, thumb_mcp.x) + 0.005
    else:
        directional_open = abs(thumb_tip.x - thumb_ip.x) > 0.04

    thumb_straight = _joint_angle(thumb_mcp, thumb_ip, thumb_tip) > 145
    tip_far_from_index = _distance_2d(thumb_tip, index_mcp) > _distance_2d(thumb_ip, index_mcp) * 1.08
    return directional_open and thumb_straight and tip_far_from_index


def _is_finger_extended(landmarks, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    if not landmarks or len(landmarks) <= max(tip_idx, pip_idx, mcp_idx):
        return False
    tip = landmarks[tip_idx]
    pip = landmarks[pip_idx]
    mcp = landmarks[mcp_idx]
    angle = _joint_angle(mcp, pip, tip)
    return angle > 145 and _distance_2d(tip, mcp) > _distance_2d(pip, mcp) * 1.05


def _resolve_hand_label(results, hand_idx: int) -> str:
    if not (results.multi_handedness and hand_idx < len(results.multi_handedness)):
        return "Unknown"
    raw_label = results.multi_handedness[hand_idx].classification[0].label
    return HAND_LABEL_MAP.get(raw_label, "Unknown")


def _detect_digit_from_hand(hand_landmarks, hand_label: str):
    landmarks = hand_landmarks.landmark
    fingers = (
        _is_thumb_extended(landmarks, hand_label),
        _is_finger_extended(landmarks, *FINGER_SPECS["index"]),
        _is_finger_extended(landmarks, *FINGER_SPECS["middle"]),
        _is_finger_extended(landmarks, *FINGER_SPECS["ring"]),
        _is_finger_extended(landmarks, *FINGER_SPECS["pinky"]),
    )
    return DIGIT_MAPPING.get(fingers)

 
def _draw_hand_annotations(frame, hand_landmarks, hand_label: str, frame_width: int, frame_height: int) -> None:
    wrist = hand_landmarks.landmark[0]
    wrist_x = int(wrist.x * frame_width)
    wrist_y = int(wrist.y * frame_height)
    cv2.putText(
        frame,
        hand_label,
        (wrist_x + 5, max(25, wrist_y - 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 200, 0),
        2,
        cv2.LINE_AA,
    )
    for idx, landmark in enumerate(hand_landmarks.landmark):
        x_px = int(landmark.x * frame_width)
        y_px = int(landmark.y * frame_height)
        cv2.putText(
            frame,
            str(idx),
            (x_px + 5, y_px - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def _draw_overlay(frame, frame_width: int, recognized_digit) -> None:
    if recognized_digit is not None:
        cv2.putText(
            frame,
            recognized_digit,
            (frame_width - 60, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )
    cv2.putText(
        frame,
        "Press ESC to exit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (50, 255, 50),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    _ensure_mediapipe_ascii_graph_path()
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (index 0).")

    try:
        with _suppress_native_stderr():
            hands_instance = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        consecutive_failures = 0
        max_consecutive_failures = 30

        with hands_instance as hands:
            # Warm-up: trigger lazy model loading while still in suppressed scope
            with _suppress_native_stderr():
                _blank = cv2.cvtColor(np.zeros((2, 2, 3), dtype=np.uint8), cv2.COLOR_BGR2RGB)
                hands.process(_blank)

            while True:
                success, frame = cap.read()
                if not success:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        raise RuntimeError("Webcam stopped responding after repeated failures.")
                    continue
                consecutive_failures = 0

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)
                recognized_digit = None

                frame_height, frame_width, _ = frame.shape

                if results.multi_hand_landmarks and results.multi_handedness:
                    num_hands = min(len(results.multi_hand_landmarks), len(results.multi_handedness))
                    for hand_idx in range(num_hands):
                        hand_landmarks = results.multi_hand_landmarks[hand_idx]
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style(),
                        )

                        hand_label = _resolve_hand_label(results, hand_idx)

                        detected_digit = _detect_digit_from_hand(hand_landmarks, hand_label)
                        if recognized_digit is None and detected_digit is not None:
                            recognized_digit = detected_digit

                        _draw_hand_annotations(frame, hand_landmarks, hand_label, frame_width, frame_height)

                _draw_overlay(frame, frame_width, recognized_digit)
                cv2.imshow("MediaPipe Hand Landmark Detection", frame)

                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
