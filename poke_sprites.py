import os
import re
import cv2
import numpy as np

ROOT = r"C:\Users\toxy4\AppData\Roaming\POKEROK\bin\Game\assets"
FOCUS = [
    os.path.join(ROOT, "squeeze_dynamic"),
    os.path.join(ROOT, "hand_history_tables"),
]
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga", ".gif")
SHEET = r"C:\poker\sprites_sheet.jpg"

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


def dims_of(p):
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        return ""
    return "{}x{}".format(img.shape[1], img.shape[0])


print("=== 1. ИМЕНА ФАЙЛОВ В ДВУХ ПАПКАХ ===")
for d in FOCUS:
    if not os.path.isdir(d):
        print("\nНЕТ ПАПКИ:", d)
        continue
    files = sorted(os.listdir(d))
    print("\n--- {}   файлов: {}".format(d, len(files)))
    print(" | ".join(files))

print("\n=== 2. ПОИСК КАРТОЧНЫХ ИМЁН ВО ВСЁМ assets ===")
all_imgs = walk_images(ROOT)
print("картинок всего:", len(all_imgs))

cands = [p for p in all_imgs
         if CARD_NAME.search(os.path.basename(p)) or CARD_WORD.search(os.path.basename(p))]

print("кандидатов по имени:", len(cands))
for p in cands[:150]:
    try:
        size = os.path.getsize(p)
    except OSError:
        size = -1
    print("{:>8}  {:<11}  {}".format(size, dims_of(p), p))

if not cands:
    print("\nпо именам ничего — показываю 60 самых маленьких картинок")
    small = []
    for p in all_imgs:
        try:
            small.append((os.path.getsize(p), p))
        except OSError:
            pass
    small.sort()
    for size, p in small[:60]:
        print("{:>8}  {:<11}  {}".format(size, dims_of(p), p))
    cands = [p for _, p in small[:60]]

print("\n=== 3. ЛИСТ КАРТИНОК ДЛЯ ГЛАЗ ===")
tiles = []
for p in cands[:60]:
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        continue
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3:4] / 255.0
        img = (img[:, :, :3] * a + 40 * (1 - a)).astype(np.uint8)
    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = 96.0 / max(w, h)
    t = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
    t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    tiles.append(t)

if tiles:
    cell = max(t.shape[0] for t in tiles)
    cell_w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, cell - t.shape[0], 0, cell_w - t.shape[1],
                                cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    rows = []
    for i in range(0, len(tiles), 10):
        row = tiles[i:i + 10]
        while len(row) < 10:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    cv2.imwrite(SHEET, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("лист сохранён:", SHEET, sheet.shape[1], "x", sheet.shape[0])
else:
    print("ни одной картинки не прочиталось")