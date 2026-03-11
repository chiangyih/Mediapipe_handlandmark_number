# MediaPipe 手部地標數字辨識與測試

## 專案概述
本專案建立一套透過 MediaPipe Hands 與 OpenCV 即時蒐集攝影機影像並辨識手勢所代表數字的實驗環境。`main.py` 使用 MediaPipe CPU 模型進行手部地標（21 個點）偵測，進一步判斷各手指是否伸直並依照預定的指法映射到 0~9 的數字，同時在畫面上疊加手指索引、左右手標籤與辨識到的數字提示。程式為 Windows 兼容，針對路徑中包含非 ASCII 字元的 MediaPipe 套件自動備份到暫存區並改用短檔名以避免 native DLL 讀取錯誤。

## 依賴與環境
- Python 3.12 以上（`pyproject.toml` 指定 `requires-python = ">=3.12"`）
- 透過 pip 安裝的核心相依：`mediapipe==0.10.14`、`opencv-python>=4.10.0.84`
- Visual C++ 相關 runtime（MediaPipe 與 OpenCV 須要）
- 建議以虛擬環境搭配 `pyproject.toml` 安裝依賴：
	```bash
	python -m pip install -U pip
	pip install -r requirements.txt  # 或使用 poetry/uvicorn 等工具產生的 lock
	```

## 核心程式 (`main.py`)
1. 啟動攝影機 (`cv2.VideoCapture(0)`)；若打不開，就會拋出 `RuntimeError`。
2. 透過 `_load_mediapipe_ascii_safe()` 保證即使安裝路徑含中英文也能載入模型，並由 `_ensure_mediapipe_ascii_graph_path()` 修正 binarypb 的路徑。
3. MediaPipe Hands 設定成最多追蹤兩隻手，並在每站循環中：
	 * 撈取帧、轉 RGB、送進 `hands.process`；若連續 30 次抓不到 frame，會報錯。
	 * 為每隻辨識到的手畫出連線、標注手部編號與左右手方向。
	 * 透過 `_detect_digit_from_hand()` 依序檢查拇指與四指是否伸直，搭配 `DIGIT_MAPPING` 將布林 tuple 轉成數字字串。
	 * 只要在任一手上找到第一個有效的數字，就會在右上角疊加該數字；同時底部顯示「Press ESC to exit」。
4. 使用 `try/finally` 確保 `cap.release()` 與 `cv2.destroyAllWindows()` 永遠執行。

### 小技巧
- `_distance_2d()` 與 `_joint_angle()` 先檢查 `None`、無限與 `NaN`，避免 OpenCV 畫圖或 `math.hypot` 拋出錯誤。
- `_is_thumb_extended()` 會根據手掌方向調整拇指開啟的判斷邏輯；`_is_finger_extended()` 透過關節角度與距離做雙重判斷。

## 分析與驗證輔助腳本
- `analyze_bugs.py`：手動列出 15 個主程式潛在問題（角度計算、輸入值邊界、資源清理等）並印出分析結果，方便開發時快速理解安全防護。
- `verify_bugs.py`：針對已發現的漏洞（如 tuple 指派、除以零判斷）提供 demonstrative 範例，可在開發前後跑一次確認假設。

## 單元測試與保護
這個專案以多個測試模擬不同場景，確保 main.py 關鍵邏輯在各種邊界條件下仍能安全執行：
1. `test_main.py`：用 `unittest` 透過 fake capture/hand objects 驗證手部地標繪製、數字映射與左右手辨識行為，並確認 `cap.release()` 在每次退出時真的被呼叫。
2. `test_edge_cases.py`：針對 vector 角度、缺失 landmarks、NaN/無限值、list 長度不一致等 edge case，保證算角度時的防禦式寫法穩健。
3. `test_mediapipe_assumptions.py`：記錄 MediaPipe 應維持哪些資料一致性（21 個 landmark、handedness 同步），並教導在資料異常時如何防禦。
4. `test_none_handling.py`：重點驗證 `_distance_2d()` 對 `None` 的等價檢查，以及 NaN/Infinity 的傳播行為。
5. `test_resource_cleanup.py`：確保 `main()` 無論正常結束或例外，都會釋放攝影機、關閉視窗。
6. `test_crash_scenario.py`：模擬攝影機短暫掉線後應該跳過該 frame 而不是整個程式崩潰。

## 執行說明
1. 啟動辨識：`python main.py`，視窗會即時顯示手部 landmarks 與目前辨識到的數字；按 ESC 結束。
2. 建議搭配 `python -m pip install -r requirements.txt` 跟 `pyproject.toml` 指定的版本，避免 media pipe 與 opencv 不相容。
3. 開發驗證：`python -m pytest` 或針對特定檔案跑 `python test_main.py`、`python test_edge_cases.py` 等。
4. 深度分析：`python analyze_bugs.py` 與 `python verify_bugs.py` 可列出手動檢查與驗證資訊，幫助補強邏輯。

## 檔案架構一覽
| 檔案 | 用途 |
| --- | --- |
| `main.py` | 即時手勢辨識主程式，讀取 webcam、運算手指角度與建構 UI overlay。 |
| `analyze_bugs.py` / `verify_bugs.py` | 手動分析及驗證專案內可能發生的錯誤或假設。 |
| `test_*.py` | 使用 `unittest` 與 mock 物件的單元測試，覆蓋資源釋放、edge case、MediaPipe 假設等。 |
| `pyproject.toml` & `uv.lock` | 定義依賴版本與專案基本設定。 |

歡迎進一步延伸數字辨識、加入 GUI 或整合其他 MediaPipe 模組。
