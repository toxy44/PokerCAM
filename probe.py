import os
import cv2
import numpy as np
from ultralytics import YOLO

CROP = r"C:\poker\crop_preview.png"
OUT_SHEET = r"C:\poker\probe_sheet.jpg"
MODEL = r"C:\poker\runs\detect\train\weights\best.pt"

NAMES = ['Tc', 'Td', 'Th', 'Ts', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']

img = cv2.imread(CROP)
if img is None:
    raise SystemExit("нет " + CROP)
h, w = img.shape[:2]
print("кроп:", w, "x", h)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

boxes = []
for c in cnts:
    x, y, cw, ch = cv2.boundingRect(c)
    if cw * ch < 0.0012 * w * h:
        continue
    ar = cw / float(ch)
    if 0.45 < ar < 1.0:
        boxes.append((x, y, cw, ch))
    elif 1.0 <= ar < 2.2:
        half = cw // 2
        boxes.append((x, y, half, ch))
        boxes.append((x + half, y, cw - half, ch))

print("найдено белых прямоугольников:", len(boxes))

model = YOLO(MODEL)
tiles = []
for i, (x, y, cw, ch) in enumerate(boxes):
    m = int(ch * 0.08)
    x1, y1 = max(0, x - m), max(0, y - m)
    x2, y2 = min(w, x + cw + m), min(h, y + ch + m)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        continue

    big = cv2.resize(crop, (crop.shape[1] * 4, crop.shape[0] * 4),
                     interpolation=cv2.INTER_CUBIC)
    res = model.predict(big, imgsz=640, conf=0.15, verbose=False)[0]

    found = []
    if res.boxes is not None:
        for j in range(len(res.boxes)):
            cls = int(res.boxes.cls[j].item())
            cf = float(res.boxes.conf[j].item())
            found.append("{} {:.2f}".format(NAMES[cls], cf))

    print("карта {}: {}x{} -> {}".format(
        i + 1, cw, ch, ", ".join(found) if found else "— ничего"))

    t = cv2.resize(crop, (110, 150))
    t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    label = found[0] if found else "?"
    cv2.putText(t, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    tiles.append(t)

if tiles:
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    sheet = np.vstack(rows)
    sheet = cv2.resize(sheet, (sheet.shape[1] * 2, sheet.shape[0] * 2),
                       interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(OUT_SHEET, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("\nлист:", OUT_SHEET)