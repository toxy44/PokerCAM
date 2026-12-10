import os
import glob
import cv2
import numpy as np

SRC_DIRS = [r"C:\poker\screens_crop2", r"C:\poker\screens_new"]
OUT_DIR = r"C:\poker\corners"
SHEET = r"C:\poker\corners_sheet.jpg"
MAP = r"C:\poker\corners_map.txt"
os.makedirs(OUT_DIR, exist_ok=True)


def card_rects(img):
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 160), (180, 75, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw * ch < 0.0008 * w * h:
            continue
        ar = cw / float(ch)
        if 0.5 <= ar <= 0.95:
            out.append((x, y, cw, ch))
        elif 0.95 < ar <= 1.9:          # две карты слиплись — делим пополам
            half = cw // 2
            out.append((x, y, half, ch))
            out.append((x + half, y, cw - half, ch))
    return out


files = []
for d in SRC_DIRS:
    files += sorted(glob.glob(os.path.join(d, "*.png")))
    files += sorted(glob.glob(os.path.join(d, "*.jpg")))
print("кадров:", len(files))

corners = []
for p in files:
    img = cv2.imread(p)
    if img is None:
        continue
    for (x, y, cw, ch) in card_rects(img):
        cwid, chei = int(cw * 0.45), int(ch * 0.40)
        if cwid < 8 or chei < 8:
            continue
        crop = img[y:y + chei, x:x + cwid]
        if crop.size:
            corners.append((os.path.basename(p), crop))

print("уголков нарезано:", len(corners))
if not corners:
    raise SystemExit("ничего не нарезалось")

feats = []
for _, c in corners:
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    f1 = cv2.resize(g, (24, 32)).astype(np.float32).ravel()
    f1 = (f1 - f1.mean()) / (f1.std() + 1e-6)
    f2 = np.array(cv2.mean(c)[:3], dtype=np.float32) / 255.0
    feats.append(np.concatenate([f1, f2 * 3.0]))
F = np.array(feats)

centroids, groups = [], []
THR = 0.30
for i, f in enumerate(F):
    if not centroids:
        centroids.append(f)
        groups.append([i])
        continue
    d = [float(np.linalg.norm(f - c)) / np.sqrt(len(f)) for c in centroids]
    j = int(np.argmin(d))
    if d[j] < THR:
        groups.append(groups[j])
        groups[j].append(i)
    else:
        centroids.append(f)
        groups.append([i])

print("групп (уникальных уголков):", len(groups))

tiles = []
for n, g in enumerate(groups, 1):
    c = corners[g[0]][1]
    cv2.imwrite(os.path.join(OUT_DIR, "c{:02d}.png".format(n)), c)
    t = cv2.resize(c, (72, 96))
    t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(t, "{} ({})".format(n, len(g)), (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    tiles.append(t)

while len(tiles) % 8:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
sheet = np.vstack(rows)
sheet = cv2.resize(sheet, (sheet.shape[1] * 2, sheet.shape[0] * 2),
                   interpolation=cv2.INTER_NEAREST)
cv2.imwrite(SHEET, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("лист:", SHEET, sheet.shape[1], "x", sheet.shape[0])

with open(MAP, "w", encoding="utf-8") as f:
    f.write("# Справа от = напиши карту: ранг 2..9,T,J,Q,K,A + масть c/d/h/s\n")
    f.write("# Пример: 1=9c   2=2d   3=Kh\n")
    f.write("# Мусорные группы оставь пустыми.\n")
    for n in range(1, len(groups) + 1):
        f.write("{}=\n".format(n))
print("файл для названий:", MAP)