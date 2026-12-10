import os
import glob
import cv2
import numpy as np

SRC_DIRS = [r"C:\poker\screens_crop2", r"C:\poker\screens_new"]
OUT = r"C:\poker\cards_raw"
SHEET = r"C:\poker\cards_raw_sheet.jpg"
os.makedirs(OUT, exist_ok=True)

MIN_AREA = 3500
MAX_AREA = 70000
AR_MIN, AR_MAX = 0.55, 0.88
FILL_MIN = 0.72
SURROUND_MAX = 170


def detect(img):
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 185), (180, 65, 255))
    k = np.ones((5, 5), np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, k, iterations=2)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k, iterations=1)
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < MIN_AREA or area > MAX_AREA:
            continue
        ar = cw / float(ch)
        if not (AR_MIN <= ar <= AR_MAX):
            continue
        if cv2.contourArea(c) / float(area) < FILL_MIN:
            continue

        pad = 8
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + cw + pad), min(h, y + ch + pad)
        ring = np.ones((y2 - y1, x2 - x1), np.uint8) * 255
        ring[y - y1:y - y1 + ch, x - x1:x - x1 + cw] = 0
        vals = hsv[y1:y2, x1:x2, 2][ring > 0]
        if len(vals) == 0 or float(np.mean(vals)) > SURROUND_MAX:
            continue

        boxes.append([x, y, cw, ch])

    # убираем вложенные и почти одинаковые
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    keep = []
    for b in boxes:
        ok = True
        for k2 in keep:
            ix = max(0, min(b[0] + b[2], k2[0] + k2[2]) - max(b[0], k2[0]))
            iy = max(0, min(b[1] + b[3], k2[1] + k2[3]) - max(b[1], k2[1]))
            inter = ix * iy
            union = b[2] * b[3] + k2[2] * k2[3] - inter
            if union > 0 and inter / float(union) > 0.35:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


files = []
for d in SRC_DIRS:
    if os.path.isdir(d):
        files += sorted(glob.glob(os.path.join(d, "*.png")))
        files += sorted(glob.glob(os.path.join(d, "*.jpg")))
print("кадров:", len(files))

saved = []
for p in files:
    img = cv2.imread(p)
    if img is None:
        continue
    base = os.path.splitext(os.path.basename(p))[0]
    boxes = detect(img)
    if boxes:
        print("{}: {}".format(base, len(boxes)))
    for i, (x, y, cw, ch) in enumerate(boxes):
        crop = img[y:y + ch, x:x + cw]
        if crop.size == 0:
            continue
        name = "{}_k{:02d}.png".format(base, i)
        cv2.imwrite(os.path.join(OUT, name), crop)
        saved.append((name, cw, ch, crop))

print("карт сохранено:", len(saved))
if not saved:
    raise SystemExit("ни одной карты — пришли вывод")

sizes = [(cw, ch) for _, cw, ch, _ in saved]
print("размеры: min {}x{}, max {}x{}".format(
    min(s[0] for s in sizes), min(s[1] for s in sizes),
    max(s[0] for s in sizes), max(s[1] for s in sizes)))

tiles = []
for name, cw, ch, crop in saved[:64]:
    t = cv2.resize(crop, (96, 134), interpolation=cv2.INTER_CUBIC)
    t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(t, "{}x{}".format(cw, ch), (5, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    tiles.append(t)

while len(tiles) % 8:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
sheet = np.vstack(rows)
sheet = cv2.resize(sheet, (sheet.shape[1] * 2, sheet.shape[0] * 2),
                   interpolation=cv2.INTER_NEAREST)
cv2.imwrite(SHEET, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("лист:", SHEET, sheet.shape[1], "x", sheet.shape[0])