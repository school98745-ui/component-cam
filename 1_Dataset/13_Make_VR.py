"""
ทำภาพระยะใกล้ของ R ปรับค่าได้หลายแบบ จากรูปที่ตัดใน 12_Cut_VR.py แล้วรวมกับภาพเดิมบางส่วน กันลืมของที่เคยรู้จัก
สองแบบ: ปลายนิ้วหนีบ (ใช้ 9_Make_Pinch.py) กับวางเฉยๆ ไม่มีมือ

วิธีใช้: python 13_Make_VR.py   แล้วเทรนรอบ 5 ใน 2_Train/3_Train_Close.py
"""
import importlib
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

pinch = importlib.import_module("9_Make_Pinch")

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ROOT = "D:/deep pro/Datasets"
OUT = ROOT + "/close62"
HOW_MANY = {"train": 3900, "val": 280, "test": 480}
SHARE = {57: 0.35, 58: 0.39, 36: 0.10, 99: 0.16}    # วอลลุ่ม ทริมพอต LDR และของที่ไม่รู้จัก (99) ซึ่งไม่ใส่ป้าย
REAL = 0.6              # ใช้รูปถ่ายจริงกี่ส่วน ที่เหลือเป็นภาพ 3 มิติ
PLAIN = 0.35            # ภาพที่ไม่มีมือ
KEEP_OLD = 5000         # ภาพเดิมที่เอามาสอนซ้ำ
WORKERS = 5

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

pinch.OUT = ROOT + "/close_vr"
pinch.HAS_LEGS.add(58)


def plain(job):
    """ของวางอยู่หน้าฉาก ไม่มีมือ"""
    split, number, bg_file, file, _ = job
    rng, noise = random.Random(f"plain{split}{number}"), np.random.default_rng(number)
    size = pinch.SIZE
    bg = cv2.imread(bg_file)
    side = int(min(bg.shape[:2]) * rng.uniform(0.3, 0.95))
    x, y = rng.randint(0, bg.shape[1] - side), rng.randint(0, bg.shape[0] - side)
    image = cv2.resize(bg[y:y + side, x:x + side], (size, size)).astype(np.float32)
    if rng.random() < 0.5:      # โต๊ะหรือกระดาษสีเรียบ
        image = image * rng.uniform(0.03, 0.25) + rng.uniform(60, 215) * np.array([rng.uniform(0.85, 1.05) for _ in range(3)])
    color, alpha, *_ = pinch.tilt(cv2.imread(file, cv2.IMREAD_UNCHANGED), size * rng.uniform(0.3, 0.9), rng, rng.uniform(0.6, 1))
    d = alpha.shape[0]
    x, y = [int(size * rng.uniform(0.4, 0.6) - d / 2) for _ in range(2)]
    shadow = cv2.GaussianBlur(alpha, (0, 0), 6) * rng.uniform(0, 0.5)
    image, _ = pinch.scenes.put(image, np.zeros_like(color), shadow, x + rng.randint(-8, 8), y + rng.randint(-8, 8), [])
    image, full = pinch.scenes.put(image, color, alpha, x, y, [])
    ys, xs = np.nonzero(full > 0.5)
    if full.sum() < 0.7 * alpha.sum() or len(xs) < 200:
        return 0
    x1, x2, y1, y2 = xs.min() / size, (xs.max() + 1) / size, ys.min() / size, (ys.max() + 1) / size
    name = f"{pinch.OUT}/{split}_pinch/%s/{number:05d}"
    cv2.imwrite(name % "images" + ".jpg", pinch.soft_camera(image, rng, noise), [1, rng.randint(60, 92)])
    with open(name % "labels" + ".txt", "w") as f:
        f.write(f"{os.path.basename(file)[:2]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
    return 1


def make(job):
    done = plain(job) if random.Random(f"kind{job[0]}{job[1]}").random() < PLAIN else pinch.make(job)
    if done and os.path.basename(job[3]).startswith("99"):      # ภาพของที่ไม่รู้จัก ป้ายต้องว่าง โมเดลจะได้เงียบ
        open(f"{pinch.OUT}/{job[0]}_pinch/labels/{job[1]:05d}.txt", "w").close()
    return done


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if os.path.exists(pinch.OUT):
        raise SystemExit(f"มี {pinch.OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    backgrounds = pinch.scenes.backgrounds()
    for split, count in HOW_MANY.items():
        os.makedirs(f"{pinch.OUT}/{split}_pinch/images")
        os.makedirs(f"{pinch.OUT}/{split}_pinch/labels")
        real, drawn = {k: [] for k in SHARE}, {k: [] for k in SHARE}
        for folder in ("cutouts", "cutouts_vr"):
            for f in sorted(os.listdir(f"{ROOT}/{folder}/{split}")):
                if int(f[:2]) in SHARE and (f[:2] != "36" or f[3] == "k"):     # รูปถ่าย LDR ชุดเดิมเห็นแต่ขายาวๆ ไม่ใช้
                    (drawn if f[3] == "k" else real)[int(f[:2])].append(f"{ROOT}/{folder}/{split}/{f}")
        hands = [f"{ROOT}/hands/{split}/{f}" for f in sorted(os.listdir(f"{ROOT}/hands/{split}"))]
        rng, jobs = random.Random(split), []
        for i in range(count):
            kind = rng.choices(list(SHARE), list(SHARE.values()))[0]
            some = real[kind] if not drawn[kind] or real[kind] and rng.random() < (REAL if kind != 58 else 0.35) else drawn[kind]
            jobs.append((split, i, backgrounds[split][i % len(backgrounds[split])], rng.choice(some), hands))
        with Pool(WORKERS) as pool:
            print(split, "ได้", sum(pool.imap_unordered(make, jobs, 20)), "ภาพ", flush=True)
        os.rename(f"{pinch.OUT}/{split}_pinch", f"{OUT}/{split}_vr")
    old = [f"{OUT}/train_{s}/images/{f}" for s in ("table", "wires", "main", "pinch", "r", "r2") for f in sorted(os.listdir(f"{OUT}/train_{s}/images"))]
    new = [f"{OUT}/train_vr/images/{f}" for f in sorted(os.listdir(f"{OUT}/train_vr/images")) if f.endswith(".jpg")]
    with open(OUT + "/train_vr.txt", "w", newline="\n") as f:
        f.write("\n".join(new + random.Random(0).sample(old, KEEP_OLD)) + "\n")
    with open(ROOT + "/close62.yaml", encoding="utf-8") as f:
        names = f.read()
    with open(ROOT + "/close62_vr.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"path: {OUT}\ntrain: train_vr.txt\nval: val_vr/images\ntest: test_vr/images\n{names[names.index('names:'):]}")
