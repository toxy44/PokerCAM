import os
import glob
import torch

BASE = r"C:\poker\cards_base"
EXTS = (".jpg", ".jpeg", ".png")


def count_files(path, exts):
    if not os.path.isdir(path):
        return 0
    return len([f for f in os.listdir(path) if f.lower().endswith(exts)])


print("=== папки с картинками ===")
img_dirs = [p for p in glob.glob(os.path.join(BASE, "**", "images"), recursive=True)
            if os.path.isdir(p)]
for p in img_dirs:
    print("{:>6}  {}".format(count_files(p, EXTS), p))

print("\n=== папки с разметкой ===")
lbl_dirs = [p for p in glob.glob(os.path.join(BASE, "**", "labels"), recursive=True)
            if os.path.isdir(p)]
for p in lbl_dirs:
    print("{:>6}  {}".format(count_files(p, ".txt"), p))


def find_split(name):
    for cand in (os.path.join(BASE, name, "images"), os.path.join(BASE, name)):
        if os.path.isdir(cand) and count_files(cand, EXTS) > 0:
            return cand
    return None


train = find_split("train")
valid = find_split("valid") or find_split("test")

print("\n=== сплиты ===")
print("train:", train)
print("valid:", valid)

names = ['10c', '10d', '10h', '10s', '2c', '2d', '2h', '2s', '3c', '3d', '3h', '3s',
         '4c', '4d', '4h', '4s', '5c', '5d', '5h', '5s', '6c', '6d', '6h', '6s',
         '7c', '7d', '7h', '7s', '8c', '8d', '8h', '8s', '9c', '9d', '9h', '9s',
         'Ac', 'Ad', 'Ah', 'As', 'Jc', 'Jd', 'Jh', 'Js', 'Kc', 'Kd', 'Kh', 'Ks',
         'Qc', 'Qd', 'Qh', 'Qs']
names = ['T' + n[2:] if n.startswith("10") else n for n in names]

if train and valid:
    yaml_path = r"C:\poker\data_fixed.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("train: {}\n".format(train.replace("\\", "/")))
        f.write("val: {}\n".format(valid.replace("\\", "/")))
        f.write("nc: 52\n")
        f.write("names: {}\n".format(names))
    print("\nсоздан:", yaml_path)
    print(open(yaml_path, encoding="utf-8").read()[:400])
else:
    print("\nНЕ НАШЁЛ train/valid — пришли вывод выше")

print("\n=== железо ===")
print("cuda доступна:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("видеокарта:", torch.cuda.get_device_name(0))
    print("память, ГБ:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
else:
    print("видеокарта: нет, считаем на процессоре")
print("потоков CPU:", os.cpu_count())