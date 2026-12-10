import os
import glob
import random
import shutil
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

SCREENS = r"C:\poker\screens_crop"
CLEAN = r"C:\poker\screens_clean"
MARKED = r"C:\poker\screens_marked"
DS = r"C:\poker\pokerok"
MODEL = r"C:\poker\runs\detect\train\weights\best.pt"

CONF = 0.20      # порог уверенности для авторазметки
IMG_SIZE = 960   # крупнее, чем при обучении: на скринах карты мелкие
DIFF = 2.0       # порог "кадр отличается от предыдущего"

NAMES = ['Tc', 'Td', 'Th', 'Ts', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']

for d in (CLEAN, MARKED, os.path.join(DS, "train", "images"),
          os.path.join(DS, "train", "labels"),
          os.path.join(DS, "valid", "images"),
          os.path.join(DS, "valid", "labels")):
    os.makedirs(d, exist_ok=True)

# ---------- 1. убираем почти одинаковые кадры ----------
files = sorted(glob.glob(os.path.join(SCREENS, "*.png")) +
               glob.glob(os.path.join(SCREENS, "*.jpg")))
print("найдено скриншотов:", len(files))

prev = None
kept = []
for p in files:
    img = cv2.imread(p)
    if img is None:
        continue
    sig = cv2.cvtColor(cv2.resize(img, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.int16)
    if prev is None or np.abs(sig - prev).mean() > DIFF:
        kept.append(p)
        prev = sig

print("после удаления дублей:", len(kept))
for p in kept:
    shutil.copy2(p, os.path.join(CLEAN, os.path.basename(p)))

# ---------- 2. авторазметка ----------
model = YOLO(MODEL)
conf_hist = []
per_image = []
cls_seen = Counter()

for p in kept:
    res = model.predict(p, imgsz=IMG_SIZE, conf=CONF, verbose=False)[0]
    name = os.path.splitext(os.path.basename(p))[0]
    lines = []
    boxes = res.boxes
    if boxes is not None and len(boxes) > 0:
        for i in range(len(boxes)):
            cls = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            cx, cy, w, h = boxes.xywhn[i].tolist()
            if w < 0.01 or h < 0.01:
                continue
            lines.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(cls, cx, cy, w, h))
            conf_hist.append(conf)
            cls_seen[NAMES[cls]] += 1
    with open(os.path.join(DS, "_tmp_labels", name + ".txt") if False else
              os.path.join(CLEAN, name + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    per_image.append(len(lines))
    cv2.imwrite(os.path.join(MARKED, name + ".png"), res.plot())

# ---------- 3. статистика ----------
per_image = np.array(per_image)
print("\n=== СКОЛЬКО КАРТ НАШЛА МОДЕЛЬ ===")
print("картин с 0 карт:   ", int((per_image == 0).sum()))
print("картин с 2 картами:", int((per_image == 2).sum()))
print("картин с 3-5:      ", int(((per_image >= 3) & (per_image <= 5)).sum()))
print("картин с 6+ (мусор):", int((per_image >= 6).sum()))

if conf_hist:
    c = np.array(conf_hist)
    print("\nуверенность: медиана {:.2f}, 25-й процентиль {:.2f}".format(
        float(np.median(c)), float(np.percentile(c, 25))))
print("всего рамок:", len(conf_hist))
print("классов встретилось:", len(cls_seen), "из 52")
print("самые частые:", cls_seen.most_common(10))

# ---------- 4. делим на train/valid ----------
good = [p for p, n in zip(kept, per_image) if n >= 1]
random.Random(1).shuffle(good)
n_val = max(10, int(len(good) * 0.15))
val, train = good[:n_val], good[n_val:]

for split, items in (("train", train), ("valid", val)):
    for p in items:
        b = os.path.splitext(os.path.basename(p))[0]
        shutil.copy2(p, os.path.join(DS, split, "images", b + ".png"))
        lbl = os.path.join(CLEAN, b + ".txt")
        if os.path.exists(lbl):
            shutil.copy2(lbl, os.path.join(DS, split, "labels", b + ".txt"))

print("\ntrain:", len(train), " valid:", len(val))

yaml_path = r"C:\poker\data_pokerok.yaml"
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write("train: C:/poker/pokerok/train/images\n")
    f.write("val: C:/poker/pokerok/valid/images\n")
    f.write("nc: 52\n")
    f.write("names: {}\n".format(NAMES))
print("создан:", yaml_path)
print("\nкартинки с рамками для глаза: ", MARKED)