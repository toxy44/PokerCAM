import os

ROOTS = [r"C:\Program Files", r"C:\Program Files (x86)",
         os.path.expanduser(r"~\AppData\Local"),
         os.path.expanduser(r"~\AppData\Roaming")]
EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")

hits = []
for root in ROOTS:
    if not os.path.isdir(root):
        continue
    base_depth = root.count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath.count(os.sep) - base_depth > 5:
            dirnames[:] = []
            continue
        low = dirpath.lower()
        if "poker" in low or "покер" in low:
            imgs = [f for f in filenames if f.lower().endswith(EXTS)]
            if imgs:
                hits.append((len(imgs), dirpath))

hits.sort(reverse=True)
print("=== папки клиента с картинками ===")
for n, d in hits[:40]:
    print("{:>5}  {}".format(n, d))
if not hits:
    print("ничего не нашёл — клиент может лежать в другом месте")

print("\n=== подозрительные на карты файлы (маленькие png) ===")
shown = 0
for n, d in hits[:6]:
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith(EXTS):
            continue
        p = os.path.join(d, f)
        try:
            size = os.path.getsize(p)
        except OSError:
            continue
        if size < 60000:
            print("{:>7}  {}".format(size, p))
            shown += 1
            if shown > 60:
                break
    if shown > 60:
        break