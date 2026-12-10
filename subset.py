import os
import glob
import random
import shutil

SRC = r"C:\poker\cards_base"
DST = r"C:\poker\cards_small"
N_TRAIN = 2500
N_VAL = 600


def pick(img_dir, lbl_dir, n, seed):
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) +
                  glob.glob(os.path.join(img_dir, "*.png")))
    random.Random(seed).shuffle(imgs)
    out = []
    for p in imgs:
        lbl = os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
        if os.path.exists(lbl):
            out.append((p, lbl))
        if len(out) >= n:
            break
    return out


for split, n, seed in (("train", N_TRAIN, 1), ("valid", N_VAL, 2)):
    pairs = pick(os.path.join(SRC, split, "images"),
                 os.path.join(SRC, split, "labels"), n, seed)
    idir = os.path.join(DST, split, "images")
    ldir = os.path.join(DST, split, "labels")
    os.makedirs(idir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    for p, l in pairs:
        shutil.copy2(p, os.path.join(idir, os.path.basename(p)))
        shutil.copy2(l, os.path.join(ldir, os.path.basename(l)))
    print(split, len(pairs))

names = ['Tc', 'Td', 'Th', 'Ts', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']

yaml_path = r"C:\poker\data_small.yaml"
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write("train: C:/poker/cards_small/train/images\n")
    f.write("val: C:/poker/cards_small/valid/images\n")
    f.write("nc: 52\n")
    f.write("names: {}\n".format(names))
print("yaml written:", yaml_path, "classes:", len(names))