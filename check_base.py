import os
import glob
import collections

BASE = r"C:\poker\cards_base"

imgs = glob.glob(os.path.join(BASE, "**", "*.jpg"), recursive=True) + \
       glob.glob(os.path.join(BASE, "**", "*.png"), recursive=True)
lbls = [p for p in glob.glob(os.path.join(BASE, "**", "*.txt"), recursive=True)
        if os.path.basename(p) != "classes.txt"]

print("картинок:", len(imgs))
print("файлов разметки:", len(lbls))

cls = collections.Counter()
for p in lbls:
    with open(p, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if parts:
                try:
                    cls[int(parts[0])] += 1
                except ValueError:
                    pass

print("классов в разметке:", len(cls))
print("примеры (id: сколько рамок):", sorted(cls.items())[:60])

for y in glob.glob(os.path.join(BASE, "**", "*.yaml"), recursive=True):
    print("\n--- yaml:", y)
    print(open(y, encoding="utf-8", errors="ignore").read()[:900])

for c in glob.glob(os.path.join(BASE, "**", "classes.txt"), recursive=True):
    print("\n--- classes.txt:", c)
    print(open(c, encoding="utf-8", errors="ignore").read()[:2000])