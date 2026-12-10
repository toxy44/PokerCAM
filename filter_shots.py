import os
import glob
import shutil

SCREENS = r"C:\poker\screens"
OUT = r"C:\poker\screens_table"
N = 159

os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(os.path.join(SCREENS, "*.png")) +
               glob.glob(os.path.join(SCREENS, "*.jpg")))
count = 0
for p in files[:N]:
    shutil.copy2(p, os.path.join(OUT, os.path.basename(p)))
    count += 1
print("скопировано:", count, "->", OUT)