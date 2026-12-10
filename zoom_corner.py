import os
import re
import cv2
import numpy as np

SHEET = r"C:\poker\sprites_sheet.jpg"
ROOT = r"C:\Users\toxy4\AppData\Roaming\POKEROK\bin\Game\assets"
OUT_DIR = r"C:\poker\zoom"
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga", ".gif")

os.makedirs(OUT_DIR, exist_ok=True)

img = cv2.imread(SHEET)
if img is None:
    raise SystemExit("нет файла " + SHEET)
H, W = img.shape[:2]
print("лист:", W, "x", H)

# области, которые увеличиваем: (x1, y1, x2, y2, имя, масштаб)
regions = [
    (0, 0, 120, 95, "corner_tiny", 10),
    (0, 0, 240, 95, "corner_wide", 6),
    (0, 90, 520, 200, "row_backs", 4),
]

for x1, y1, x2, y2, name, k in regions:
    x2 = min(x2, W)
    y2 = min(y2, H)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        continue
    big = cv2.resize(crop, (crop.shape[1] * k, crop.shape[0] * k),
                     interpolation=cv2.INTER_NEAREST)
    p = os.path.join(OUT_DIR, name + ".png")
    cv2.imwrite(p, big)
    print("сохранено:", p, big.shape[1], "x", big.shape[0])

# какие файлы дали первые плитки листа
CARD_NAME = re.compile(r"(^|[_\- ])(([2-9]|10|[tjqka])[shdc])([_\- .]|$)", re.I)
CARD_WORD = re.compile(
    r"card|deck|suit|rank|spade|heart|diamond|club|carta|karta|nominal|mast", re.I)


def walk_images(d):
    out = []
    for dp, dn, fn in os.walk(d):
        for f in fn:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(dp, f))
    return out


all_imgs = walk_images(ROOT)
cands = [p for p in all_imgs
         if CARD_NAME.search(os.path.basename(p)) or CARD_WORD.search(os.path.basename(p))]
if not cands:
    small = []
    for p in all_imgs:
        try:
            small.append((os.path.getsize(p), p))
        except OSError:
            pass
    small.sort()
    cands = [p for _, p in small[:60]]

print("\n=== первые 12 файлов, попавших на лист ===")
for p in cands[:12]:
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    d = "{}x{}".format(im.shape[1], im.shape[0]) if im is not None else "?"
    print("{:>11}  {}".format(d, p))

# атласы: крупные картинки в папках клиента
print("\n=== крупные картинки (возможные атласы) ===")
bigs = []
for p in all_imgs:
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        continue
    h, w = im.shape[:2]
    if w >= 400 and h >= 400:
        bigs.append((w * h, w, h, p))
bigs.sort(reverse=True)
for _, w, h, p in bigs[:25]:
    print("{:>5}x{:<5}  {}".format(w, h, p))