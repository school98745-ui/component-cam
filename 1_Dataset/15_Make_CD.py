"""
ทำภาพระยะใกล้ของตัวเก็บประจุ ไดโอด และ DHT22 จากรูปที่ตัดใน 14_Cut_CD.py แล้วรวมกับภาพเดิมบางส่วน กันลืมของที่เคยรู้จัก
ภาพเดิมที่เป็น C กระป๋องสีขาวเงินไม่เอามาสอนซ้ำ เพราะส่วนใหญ่เป็น C มอเตอร์มีสายไฟ ทำให้เห็นของขาวแล้วตอบ C

วิธีใช้: python 15_Make_CD.py   แล้วเทรนรอบ 6 ใน 2_Train/3_Train_Close.py
"""
import importlib
import os
import random
from multiprocessing import Pool

import cv2

vr = importlib.import_module("13_Make_VR")
pinch = vr.pinch
bad = importlib.import_module("14_Cut_CD").BAD

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ROOT = "D:/deep pro/Datasets"
OUT = ROOT + "/close62"
HOW_MANY = {"train": 4200, "val": 420, "test": 600}
SHARE = {13: 0.22, 38: 0.24, 16: 0.28, 20: 0.08, 27: 0.09, 99: 0.09}    # กระป๋อง เซรามิก ไดโอด ฟิล์ม DHT ของที่ไม่รู้จัก
SAME = {14: 13, 26: 38, 39: 38, 60: 16}     # หน้าตาแยกกันไม่ออก สอนเป็นชื่อเดียว แล้วให้แชทถามเบอร์
REAL = 0.55             # ใช้รูปถ่ายจริงกี่ส่วน ที่เหลือเป็นภาพ 3 มิติ
KEEP_OLD = 1600         # ภาพเดิมชุดอื่นที่เอามาสอนซ้ำ ส่วนภาพ R ปรับค่าได้ใช้ทุกใบ (รอบ 6 ใช้น้อยแล้วโมเดลลืม)
WHITE = 0.5             # กระป๋องที่เป็นสีขาวเงินเกินนี้ ไม่ใช้
WORKERS = 6

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

pinch.OUT = ROOT + "/close_cd"


def is_white(image):
    """ส่วนใหญ่เป็นสีขาวเงินไหม"""
    color = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2HSV)
    white = (color[..., 1] < 45) & (color[..., 2] > 165)
    return white[image[..., 3] > 128].mean() > WHITE if image.shape[2] == 4 else white.mean() > WHITE


def make(job):
    done = vr.make(job)
    kind = int(os.path.basename(job[3])[:2])
    if done and kind in SAME:
        name = f"{pinch.OUT}/{job[0]}_pinch/labels/{job[1]:05d}.txt"
        with open(name) as f:
            box = f.read().split()[1:]
        with open(name, "w") as f:
            f.write(" ".join([str(SAME[kind])] + box) + "\n")
    return done


def use_old(file):
    """ภาพเดิมใบนี้ใช้สอนต่อได้ไหม"""
    with open(file.replace("/images/", "/labels/")[:-3] + "txt") as f:
        lines = [line.split() for line in f if line.strip()]
    if any(int(line[0]) in SAME for line in lines):
        return False
    for kind, x, y, w, h in lines:
        if kind == "13":
            image = cv2.imread(file)
            H, W = image.shape[:2]
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W * 0.6, float(h) * H * 0.6     # ดูเฉพาะกลางตัว
            if is_white(image[int(y - h / 2):int(y + h / 2) + 1, int(x - w / 2):int(x + w / 2) + 1]):
                return False
    return True


def mix():
    """เขียนรายชื่อภาพที่ใช้สอน"""
    def files(name):
        return [f"{OUT}/train_{name}/images/{f}" for f in sorted(os.listdir(f"{OUT}/train_{name}/images")) if f.endswith(".jpg")]
    some = random.Random(1).sample([f for s in ("table", "wires", "main", "pinch", "r", "r2") for f in files(s)], int(KEEP_OLD * 1.6))
    with Pool(WORKERS) as pool:
        some = [f for f, good in zip(some, pool.map(use_old, some, 50)) if good][:KEEP_OLD]
    print("ภาพใหม่", len(files("cd")), "R ปรับค่าได้", len(files("vr")), "ภาพเดิม", len(some))
    with open(OUT + "/train_cd.txt", "w", newline="\n") as f:
        f.write("\n".join(files("cd") + files("vr") + some) + "\n")
    with open(ROOT + "/close62.yaml", encoding="utf-8") as f:
        names = f.read()
    with open(ROOT + "/close62_cd.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"path: {OUT}\ntrain: train_cd.txt\nval: val_cd/images\ntest: test_cd/images\n{names[names.index('names:'):]}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if os.path.exists(pinch.OUT):
        raise SystemExit(f"มี {pinch.OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    backgrounds = pinch.scenes.backgrounds()
    for split, count in HOW_MANY.items():
        os.makedirs(f"{pinch.OUT}/{split}_pinch/images")
        os.makedirs(f"{pinch.OUT}/{split}_pinch/labels")
        real, drawn = {k: [] for k in SHARE}, {k: [] for k in SHARE}
        for folder in ("cutouts", "cutouts_main", "cutouts_cd"):
            for f in sorted(os.listdir(f"{ROOT}/{folder}/{split}")):
                file, kind = f"{ROOT}/{folder}/{split}/{f}", SAME.get(int(f[:2]), int(f[:2]))
                if f[:-4] in bad[split].split():
                    continue
                if kind in SHARE and not (kind == 13 and is_white(cv2.imread(file, cv2.IMREAD_UNCHANGED))):
                    (drawn if f[3] == "k" else real)[kind].append(file)
        print(split, {k: (len(real[k]), len(drawn[k])) for k in SHARE}, flush=True)
        hands = [f"{ROOT}/hands/{split}/{f}" for f in sorted(os.listdir(f"{ROOT}/hands/{split}"))]
        rng, jobs = random.Random("cd" + split), []
        for i in range(count):
            kind = rng.choices(list(SHARE), list(SHARE.values()))[0]
            some = real[kind] if not drawn[kind] or real[kind] and rng.random() < REAL else drawn[kind]
            jobs.append((split, i, rng.choice(backgrounds[split]), rng.choice(some), hands))
        with Pool(WORKERS) as pool:
            print(split, "ได้", sum(pool.imap_unordered(make, jobs, 20)), "ภาพ", flush=True)
        os.rename(f"{pinch.OUT}/{split}_pinch", f"{OUT}/{split}_cd")
    mix()
