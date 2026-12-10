import os
import glob
import json

import cv2
from ultralytics import YOLO

SRC = r"C:\poker\screens_new"
OUT = r"C:\poker\screens_new_marked"
CFG = r"C:\poker\crop_box.json"
MODEL = r"C:\poker\runs\detect\train\weights\best.pt"

NAMES = ['Tc', 'Td', 'Th', 'Ts', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']

os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(os.path.join(SRC, "*.png")) +
               glob.glob(os.path.join(SRC, "*.jpg")))
print("скриншотов:", len(files))
if not files:
    raise SystemExit("положи скриншоты в " + SRC)

box = None
if os.path.exists(CFG):
    box = json.load(open(CFG))
    print("область стола:", box)

model = YOLO(MODEL)
total = 0
for p in files:
    img = cv2.imread(p)
    if img is None:
        continue
    if box:
        x, y, w, h = box
        crop = img[y:y + h, x:x + w]
        if crop.size == 0:
            crop = img
    else:
        crop = img

    res = model.predict(crop, imgsz=1280, conf=0.25, verbose=False)[0]
    found = []
    if res.boxes is not None and len(res.boxes) > 0:
        for i in range(len(res.boxes)):
            cls = int(res.boxes.cls[i].item())
            cf = float(res.boxes.conf[i].item())
            found.append("{} {:.2f}".format(NAMES[cls], cf))
    total += len(found)
    name = os.path.splitext(os.path.basename(p))[0]
    cv2.imwrite(os.path.join(OUT, name + ".png"), res.plot())
    print("{}: {}".format(name, ", ".join(found) if found else "— ничего"))

print()
print("всего карт найдено:", total)
print("картинки с рамками:", OUT)