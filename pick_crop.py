import os
import glob
import json

import cv2
from ultralytics import YOLO

CANDIDATE_DIRS = [r"C:\poker\screens_new", r"C:\poker\screens"]
CFG = r"C:\poker\crop_box.json"
PREVIEW = r"C:\poker\crop_preview.png"
MARKED = r"C:\poker\crop_marked.png"
MODEL = r"C:\poker\runs\detect\train\weights\best.pt"

NAMES = ['Tc', 'Td', 'Th', 'Ts', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']

src, files = None, []
for d in CANDIDATE_DIRS:
    if not os.path.isdir(d):
        continue
    f = sorted(glob.glob(os.path.join(d, "*.png")) +
               glob.glob(os.path.join(d, "*.jpg")))
    if f:
        src, files = d, f
        break

if not src:
    raise SystemExit("нет скриншотов ни в screens_new, ни в screens")

print("папка:", src)
print("файлов:", len(files))

img = cv2.imread(files[0])
if img is None:
    raise SystemExit("не прочитался " + files[0])
h, w = img.shape[:2]
print("разрешение кадра: {} x {}".format(w, h))

scale = min(1.0, 1500.0 / w, 820.0 / h)
disp = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
print("окно выбора: {} x {}   масштаб {:.2f}".format(
    disp.shape[1], disp.shape[0], scale))
print("ОБВЕДИ СТОЛ ЦЕЛИКОМ: свои карты + борд. Потом Enter. C - заново.")

x, y, cw, ch = cv2.selectROI("obvedi STOL", disp, showCrosshair=False)
cv2.destroyAllWindows()

if cw < 10 or ch < 10:
    raise SystemExit("область не выбрана — запусти ещё раз")

box = [int(x / scale), int(y / scale), int(cw / scale), int(ch / scale)]
json.dump(box, open(CFG, "w"))
print("область сохранена:", box)

bx, by, bw, bh = box
crop = img[by:by + bh, bx:bx + bw]
if crop.size == 0:
    raise SystemExit("пустая обрезка — область за пределами кадра")

cv2.imwrite(PREVIEW, crop)
print("кроп: {} x {}   ->  {}".format(crop.shape[1], crop.shape[0], PREVIEW))

model = YOLO(MODEL)
res = model.predict(crop, imgsz=1280, conf=0.25, verbose=False)[0]

found = []
if res.boxes is not None and len(res.boxes) > 0:
    for i in range(len(res.boxes)):
        cls = int(res.boxes.cls[i].item())
        cf = float(res.boxes.conf[i].item())
        found.append("{} {:.2f}".format(NAMES[cls], cf))

print()
print("на этом кадре найдено:", ", ".join(found) if found else "— ничего")
cv2.imwrite(MARKED, res.plot())
print("с рамками:", MARKED)