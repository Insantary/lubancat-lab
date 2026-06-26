import cv2
import numpy as np
import pytesseract
import re

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

VIDEO_PATH = r'test.mp4'  # 替换为你的视频路径


def detect_blue_plate(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([95, 60, 60])
    upper = np.array([135, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 6))
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        ratio = w / h if h > 0 else 0
        if area > 1500 and 2.0 < ratio < 6.5 and h > 20:
            candidates.append((area, x, y, w, h))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    _, x, y, w, h = candidates[0]
    return (x, y, w, h)


def ocr_plate(roi):
    roi = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    config = '--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    text = pytesseract.image_to_string(thresh, config=config).strip()
    return re.sub(r'[^A-Z0-9]', '', text)


cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("视频打开失败")
    exit()

print("开始处理视频...")
frame_count = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 10 != 0:
        continue

    plate_pos = detect_blue_plate(frame)
    if plate_pos:
        x, y, w, h = plate_pos
        px = max(0, x - 10)
        py = max(0, y - 10)
        pw = min(frame.shape[1], x + w + 10)
        ph = min(frame.shape[0], y + h + 10)
        roi = frame[py:ph, px:pw]

        text = ocr_plate(roi)
        print(f"[第{frame_count}帧] 位置: x={x},y={y},w={w},h={h}  识别: {text if text else '(空)'}")

        if saved < 5:
            cv2.imwrite(fr'C:\Users\fhd\Desktop\77777\roi_{frame_count}.jpg', roi)
            saved += 1
    else:
        if frame_count % 50 == 0:
            print(f"[第{frame_count}帧] 未检测到车牌")

cap.release()
print(f"\n完成，共 {frame_count} 帧，已保存 {saved} 张ROI到桌面77777文件夹")
