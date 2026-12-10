import os
import glob
import cv2
import numpy as np

SRC = r"C:\poker\screens_crop2"
files = sorted(glob.glob(os.path.join(SRC, "*.png")))
print("файлов в папке:", len(files))
if not files:
    raise SystemExit("папка пуста")

tiles = []
for p in files[:12]:
    img = cv2.imread(p)
    if img is None:
        continue
    h, w = img.shape[:2]
    print(os.path.basename(p), "->", w, "x", h)
    scale = 420.0 / w
    tiles.append(cv2.resize(img, (420, max(1, int(h * scale)))))

if not tiles:
    raise SystemExit("не прочитался ни один файл")

maxh = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, maxh - t.shape[0], 0, 0,
                            cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in tiles]

rows = []
for i in range(0, len(tiles), 3):
    row = tiles[i:i + 3]
    while len(row) < 3:
        row.append(np.zeros_like(tiles[0]))
    rows.append(np.hstack(row))

sheet = np.vstack(rows)
out = r"C:\poker\sheet.jpg"
cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("готово:", out, sheet.shape[1], "x", sheet.shape[0])