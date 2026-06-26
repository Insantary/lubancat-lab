import cv2
import numpy as np
import onnxruntime as ort
from collections import Counter

CHARS = ['京', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑',
         '苏', '浙', '皖', '闽', '赣', '鲁', '豫', '鄂', '湘', '粤',
         '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁',
         '新',
         '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
         'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
         'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
         'W', 'X', 'Y', 'Z', 'I', 'O', '-']


def decode(preds):
    pred = preds[0]  # shape: (chars, time_steps)
    pred_label = [np.argmax(pred[:, j]) for j in range(pred.shape[1])]
    result = []
    pre_c = pred_label[0]
    for c in pred_label:
        if c == pre_c or c == len(CHARS) - 1:
            if c == len(CHARS) - 1:
                pre_c = c
            continue
        result.append(c)
        pre_c = c
    return ''.join(CHARS[i] for i in result)


def detect_blue_plate(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 60, 60]), np.array([135, 255, 255]))
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 6))
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k2)
    ret = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = ret[1] if len(ret) == 3 else ret[0]
    fh, fw = frame.shape[:2]
    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if (w * h > 1500 and 2.0 < w / h < 6.5 and h > 20
                and w < fw * 0.85 and h < fh * 0.5):
            candidates.append((w * h, x, y, w, h))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1:]


def preprocess(roi):
    img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)  # BGR -> RGB
    # 先放大、锐化，再缩小给模型
    img = cv2.resize(img, (94*3, 24*3), interpolation=cv2.INTER_CUBIC)
    kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    img = cv2.filter2D(img, -1, kernel)
    img = cv2.resize(img, (94, 24), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32)
    img = (img - 127.5) / 127.5
    img = img.transpose(2, 0, 1)       # HWC -> CHW: (3, 24, 94)
    img = np.expand_dims(img, axis=0)  # (1, 3, 24, 94)
    return img


def main():
    model_path = '/home/cat/lprnet.onnx'
    print('[INFO] 加载 LPRNet 模型...')
    sess = ort.InferenceSession(model_path)
    input_name = sess.get_inputs()[0].name
    print('[INFO] 模型加载完成')

    cap = cv2.VideoCapture('/dev/video9', cv2.CAP_V4L2)
    if not cap.isOpened():
        print('[ERROR] 摄像头无法打开')
        return

    print('[INFO] 摄像头已打开，请将车牌对准摄像头...')
    print('[INFO] 按 Ctrl+C 退出')

    frame_count = 0
    results = []
    last_result = ''

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame_count += 1
            if frame_count % 10 != 0:
                continue

            plate_pos = detect_blue_plate(frame)
            if plate_pos is not None:
                x, y, w, h = plate_pos
                px = max(0, x - 10)
                py = max(0, y - 10)
                pw = min(frame.shape[1], x + w + 10)
                ph = min(frame.shape[0], y + h + 10)
                roi = frame[py:ph, px:pw]

                inp = preprocess(roi)
                outputs = sess.run(None, {input_name: inp})
                text = decode(outputs[0])

                # 只保留字母和数字
                text_alnum = ''.join(c for c in text if c.isalnum() and (c.isdigit() or c.isupper()))

                if len(text_alnum) >= 4:
                    results.append(text_alnum)
                    if len(results) > 10:
                        results.pop(0)
                    voted, count = Counter(results).most_common(1)[0]
                    if count >= 2 and voted != last_result:
                        last_result = voted
                        print(f'[RESULT] 识别车牌：{text}  字母数字：{voted}  区域：x={x},y={y},w={w},h={h}')
                else:
                    print(f'[INFO] 检测到车牌区域，识别：{text}  区域：x={x},y={y},w={w},h={h}')
            else:
                if frame_count % 60 == 0:
                    print('[INFO] 未检测到蓝色车牌，请调整摄像头角度')
                results.clear()
                last_result = ''

    except KeyboardInterrupt:
        print('\n[INFO] 退出...')
    finally:
        cap.release()
        print('[INFO] 程序已退出')


if __name__ == '__main__':
    main()
