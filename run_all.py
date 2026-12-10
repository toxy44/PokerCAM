import os
import glob
import random
import shutil
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

SCREENS = r"C:\poker\screens"
CROP = r"C:\poker\screens_crop2"
MARKED = r"C:\poker\screens_marked2"
DS = r"C:\poker\pokerok"
MODEL = r"C:\poker\runs\detect\train\weights\best.pt"
CFG = r"C:\poker\crop_box.json"

TABLE_N = 159     # первые N скринов — со столом (как ты сам увидел)
CONF = 0.20
IMG_SIZE = 960
DIFF = 2.0

NAMES = ['Tc', 'Td', 'Th', 'Ts', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']

for d in (CROP, MARKED,
         os.path.join(DS, "train", "images"), os.path.join(DS, "train", "labels"),
         os.path.join(DS, "valid", "images"), os.path.join(DS, "valid", "labels")):
    os.makedirs(d, exist_ok=True)

# ---------- 1. скриншоты ----------
files = sorted(glob.glob(os.path.join(SCREENS, "*.png")) +
              glob.glob(os.path.join(SCREENS, "*.jpg")))
print("1) скриншотов в", SCREENS, ":", len(files))
if len(files) < 5:
    raise SystemExit("скриншотов почти нет — пересними: python C:\\poker\\shots.py")

table_files = files[:TABLE_N]
print("2) берём первые", len(table_files), "(там должен быть стол)")

# ---------- 2. дубли ----------
kept, prev = [], None
for p in table_files:
    img = cv2.imread(p)
    if img is None:
        continue
    sig = cv2.cvtColor(cv2.resize(img, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.int16)
    if prev is None or np.abs(sig - prev).mean() > DIFF:
        kept.append(p)
        prev = sig
print("3) после удаления дублей:", len(kept))
if not kept:
    raise SystemExit("не осталось ни одного кадра")

# ---------- 3. обрезка ----------
if os.path.exists(CFG):
    box = json_load = None
    import json
    box = json.load(open(CFG))
    print("4) область обрезки из файла:", box)
else:
    import json
    img = cv2.imread(kept[0])
    scale = 0.75
    disp = cv2.resize(img, None, fx=scale, fy=scale)
    print("4) ОБВЕДИ МЫШКОЙ ТОЛЬКО СТОЛ (карты + борд), потом Enter.")
    print("   Окно может спрятаться за другими — найди его на панели задач.")
    x, y, w, h = cv2.selectROI("obvedi stol", disp, showCrosshair=False)
    cv2.destroyAllWindows()
    if w < 10 or h < 10:
        raise SystemExit("область не выбрана, запусти ещё раз")
    box = [int(x / scale), int(y / scale), int(w / scale), int(h / scale)]
    json.dump(box, open(CFG, "w"))
    print("   сохранено:", box)

x, y, w, h = box
upscale = 2 if w < 900 else 1

cropped = []
for i, p in enumerate(kept):
    img = cv2.imread(p)
    if img is None:
        continue
    c = img[y:y + h, x:x + w]
    if c.size == 0:
        continue
    if upscale == 2:
        c = cv2.resize(c, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    name = os.path.splitext(os.path.basename(p))[0]
    out = os.path.join(CROP, name + ".png")
    cv2.imwrite(out, c)
    cropped.append((name, out))
    if (i + 1) % 20 == 0:
        print("   обрезано", i + 1, "из", len(kept))
print("5) обрезано кадров:", len(cropped))

# ---------- 4. модель ----------
model = YOLO(MODEL)
conf_hist, per_image, cls_seen = [], [], Counter()

for i, (name, path) in enumerate(cropped):
    res = model.predict(path, imgsz=IMG_SIZE, conf=CONF, verbose=False)[0]
    lines = []
    boxes = res.boxes
    if boxes is not None and len(boxes) > 0:
        for j in range(len(boxes)):
            cls = int(boxes.cls[j].item())
            cf = float(boxes.conf[j].item())
            cx, cy, bw, bh = boxes.xywhn[j].tolist()
            if bw < 0.01 or bh < 0.01:
                continue
            lines.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(cls, cx, cy, bw, bh))
            conf_hist.append(cf)
            cls_seen[NAMES[cls]] += 1
    with open(os.path.join(CROP, name + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    cv2.imwrite(os.path.join(MARKED, name + ".png"), res.plot())
    per_image.append(len(lines))
    if (i + 1) % 20 == 0:
        print("   прогнано", i + 1, "из", len(cropped))

# ---------- 5. статистика ----------
arr = np.array(per_image)
print()
print("=== СКОЛЬКО КАРТ НАШЛА МОДЕЛЬ ===")
print("картин с 0 карт:   ", int((arr == 0).sum()))
print("картин с 2 картами:", int((arr == 2).sum()))
print("картин с 3-5:      ", int(((arr >= 3) & (arr <= 5)).sum()))
print("картин с 6+:       ", int((arr >= 6).sum()))
if conf_hist:
    c = np.array(conf_hist)
    print("уверенность: медиана {:.2f}".format(float(np.median(c))))
print("всего рамок:", len(conf_hist))
print("классов встретилось:", len(cls_seen), "из 52")
print("самые частые:", cls_seen.most_common(10))

# ---------- 6. датасет ----------
good = [(n, p) for (n, p), k in zip(cropped, per_image) if k >= 1]
random.Random(1).shuffle(good)
n_val = max(10, int(len(good) * 0.15))
val, train = good[:n_val], good[n_val:]
for split, items in (("train", train), ("valid", val)):
    for n, p in items:
        shutil.copy2(p, os.path.join(DS, split, "images", n + ".png"))
        lbl = os.path.join(CROP, n + ".txt")
        if os.path.exists(lbl):
            shutil.copy2(lbl, os.path.join(DS, split, "labels", n + ".txt"))
print()
print("train:", len(train), " valid:", len(val))
with open(r"C:\poker\data_pokerok.yaml", "w", encoding="utf-8") as f:
    f.write("train: C:/poker/pokerok/train/images\n")
    f.write("val: C:/poker/pokerok/valid/images\n")
    f.write("nc: 52\n")
    f.write("names: {}\n".format(NAMES))
print("yaml готов. Картинки с рамками: ", MARKED)