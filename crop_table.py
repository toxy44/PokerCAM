import os
import glob
import json
import cv2

SCREENS = r"C:\poker\screens_table"
CROP = r"C:\poker\screens_crop"
CFG = r"C:\poker\crop_box.json"
os.makedirs(CROP, exist_ok=True)

files = sorted(glob.glob(os.path.join(SCREENS, "*.png")) +
               glob.glob(os.path.join(SCREENS, "*.jpg")))
if not files:
    raise SystemExit("нет скриншотов в " + SCREENS)

if os.path.exists(CFG):
    box = json.load(open(CFG))
    print("беру сохранённую область:", box)
else:
    img = cv2.imread(files[0])
    print("Откроется окно. Обведи мышкой СТОЛ ПОКЕРКА, потом Enter.")
    print("Ошибся — нажми C и обведи заново.")
    x, y, w, h = cv2.selectROI("obvedi stol", img, showCrosshair=False)
    cv2.destroyAllWindows()
    if w < 10 or h < 10:
        raise SystemExit("область не выбрана")
    box = [int(x), int(y), int(w), int(h)]
    json.dump(box, open(CFG, "w"))
    print("сохранено:", box)

x, y, w, h = box
n = 0
for p in files:
    img = cv2.imread(p)
    if img is None:
        continue
    crop = img[y:y + h, x:x + w]
    if crop.size == 0:
        continue
    if w < 900:
        crop = cv2.resize(crop, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(CROP, os.path.splitext(os.path.basename(p))[0] + ".png"), crop)
    n += 1

print("обрезано:", n, "->", CROP)