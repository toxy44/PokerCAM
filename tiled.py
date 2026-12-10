import cv2
import numpy as np
from ultralytics import YOLO

CROP = r"C:\poker\crop_preview.png"
OUT = r"C:\poker\crop_tiled.png"
HERO_OUT = r"C:\poker\hero_tight.png"
MODEL = r"C:\poker\runs\detect\train\weights\best.pt"

NAMES = ['Tc', 'Td', 'Th', 'Ts', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']

TILE = 640
OVERLAP = 160
IMGSZ = 1280
CONF = 0.25
IOU_NMS = 0.45

img = cv2.imread(CROP)
if img is None:
    raise SystemExit("нет файла " + CROP)
h, w = img.shape[:2]
print("кроп:", w, "x", h)

model = YOLO(MODEL)


def tiles_of(width, height):
    step = TILE - OVERLAP
    xs = list(range(0, max(1, width - TILE + 1), step))
    ys = list(range(0, max(1, height - TILE + 1), step))
    if not xs or xs[-1] + TILE < width:
        xs.append(max(0, width - TILE))
    if not ys or ys[-1] + TILE < height:
        ys.append(max(0, height - TILE))
    return xs, ys


def detect_tiled(image, tag):
    ih, iw = image.shape[:2]
    boxes, scores, classes = [], [], []
    xs, ys = tiles_of(iw, ih)
    print("\n{}: тайлов {}x{} = {}".format(tag, len(xs), len(ys), len(xs) * len(ys)))
    for y in ys:
        for x in xs:
            tile = image[y:y + TILE, x:x + TILE]
            if tile.size == 0:
                continue
            res = model.predict(tile, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            for i in range(len(res.boxes)):
                bx1, by1, bx2, by2 = res.boxes.xyxy[i].tolist()
                boxes.append([bx1 + x, by1 + y, bx2 - bx1, by2 - by1])
                scores.append(float(res.boxes.conf[i].item()))
                classes.append(int(res.boxes.cls[i].item()))
    if not boxes:
        print("{}: ничего".format(tag))
        return image, []

    idx = cv2.dnn.NMSBoxes(boxes, scores, CONF, IOU_NMS)
    keep = np.array(idx).flatten().tolist()
    out = image.copy()
    found = []
    for k in keep:
        x, y, bw, bh = boxes[k]
        cls, cf = classes[k], scores[k]
        found.append("{} {:.2f}".format(NAMES[cls], cf))
        cv2.rectangle(out, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 255, 0), 2)
        cv2.putText(out, "{} {:.2f}".format(NAMES[cls], cf),
                    (int(x), max(14, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    print("{}: найдено {} -> {}".format(tag, len(found), ", ".join(found)))
    return out, found


full, found_full = detect_tiled(img, "весь стол")
cv2.imwrite(OUT, full)

# ---------- крупный тест: только карты игрока ----------
hx1, hy1 = int(w * 0.38), int(h * 0.62)
hx2, hy2 = int(w * 0.62), int(h * 0.95)
hero = img[hy1:hy2, hx1:hx2]
if hero.size:
    big = cv2.resize(hero, (hero.shape[1] * 3, hero.shape[0] * 3),
                     interpolation=cv2.INTER_CUBIC)
    res = model.predict(big, imgsz=1280, conf=CONF, verbose=False)[0]
    hero_found = []
    if res.boxes is not None:
        for i in range(len(res.boxes)):
            cls = int(res.boxes.cls[i].item())
            cf = float(res.boxes.conf[i].item())
            hero_found.append("{} {:.2f}".format(NAMES[cls], cf))
    print("\nкарты игрока крупно: {} -> {}".format(
        hero.shape[1], " x ".join([str(hero.shape[0])]),
        ", ".join(hero_found) if hero_found else "ничего"))
    cv2.imwrite(HERO_OUT, res.plot())

print("\nсохранено:", OUT)
print("сохранено:", HERO_OUT)