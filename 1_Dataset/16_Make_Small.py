"""
ทำภาพของตัวเล็กวางนอนบนโต๊ะหรือผ้า ถ่ายจากระยะปกติแล้วขยายทีหลัง (โหมดดูทั้งภาพทำแบบนี้)
เพราะลองกับรูปจริงแล้ว C กระป๋องดำตัวเล็กหาไม่เจอ บางระยะทายเป็นทรานซิสเตอร์
ของมาจากรูปที่ตัดไว้แล้ว พื้นมาจากมุมว่างของรูปโต๊ะจริง กับผ้าที่วาดขึ้น  ไม่ใช้รูปที่ผู้ใช้ส่งมา

วิธีใช้: python 16_Make_Small.py   แล้วเทรนรอบ 8 ใน 2_Train/3_Train_Close.py
"""
import importlib
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

cd = importlib.import_module("15_Make_CD")
pinch = cd.pinch

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ROOT = "D:/deep pro/Datasets"
OUT = ROOT + "/close62"
HOW_MANY = {"train": 4200, "val": 400, "test": 600}
SHARE = {13: 0.36, 7: 0.20, 16: 0.13, 50: 0.10, 38: 0.10, 20: 0.03, 99: 0.08}     # กระป๋อง ทรานซิสเตอร์ ไดโอด R เซรามิก ฟิล์ม ของที่ไม่รู้จัก
REAL = 0.6              # ใช้รูปถ่ายจริงกี่ส่วน ที่เหลือเป็นภาพ 3 มิติ
LONG = (0.2, 0.5)       # ของยาวกี่ส่วนของภาพ
PIXELS = (70, 260)      # ก่อนขยาย ภาพกว้างแค่กี่จุด ของตัวเล็กจึงไม่คม
CLOTH = 0.5             # พื้นเป็นผ้ากี่ส่วน ที่เหลือเป็นโต๊ะจริง
FRIEND = 0.3            # มีของอีกชิ้นอยู่ใกล้ๆ บ่อยแค่ไหน
KEEP_OLD = {"cd": 2200, "vr": 1300, "main": 700, "table": 500, "pinch": 300, "r": 250, "r2": 250, "wires": 200}      # ภาพเดิมที่เอามาทวน กันลืม
WORKERS = 4

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def cloth(rng, noise, size):
    """ผ้ามีลายทอ รอยยับ และบางครั้งมีลายพิมพ์"""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    color = cv2.cvtColor(np.uint8([[[rng.randint(0, 179), rng.randint(0, 200), rng.randint(60, 235)]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
    step, a = rng.uniform(2.5, 9), rng.uniform(0, 3.14)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    weave = (np.sin(u * 6.28 / step) + np.sin(v * 6.28 / step)) * rng.uniform(1, 9)
    folds = cv2.resize(noise.normal(0, 1, (rng.randint(3, 7),) * 2).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC) * rng.uniform(4, 20)
    image = color + (weave + folds)[..., None]
    for _ in range(rng.choice([0, 0, 1, 2])):
        paint = tuple(rng.uniform(20, 240) for _ in range(3))
        spot = (rng.randint(-40, size + 40), rng.randint(-40, size + 40))
        if rng.random() < 0.5:
            cv2.circle(image, spot, rng.randint(20, 120), paint, -1)
        else:
            cv2.line(image, spot, (rng.randint(-40, size + 40), rng.randint(-40, size + 40)), paint, rng.randint(4, 40))
    return image


def empty_place(file, rng, size):
    """มุมว่างของรูปโต๊ะจริง (ไม่ทับของที่มีป้าย) หาไม่ได้คืน None"""
    image = cv2.imread(file)
    H, W = image.shape[:2]
    with open(file.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt") as f:
        boxes = [[float(v) for v in line.split()[1:]] for line in f if line.strip()]
    for _ in range(30):
        side = int(min(H, W) * rng.uniform(0.12, 0.4))
        x, y = rng.randint(0, W - side), rng.randint(0, H - side)
        if all((bx + w / 2) * W < x or (bx - w / 2) * W > x + side or (by + h / 2) * H < y or (by - h / 2) * H > y + side for bx, by, w, h in boxes):
            return cv2.resize(image[y:y + side, x:x + side], (size, size)).astype(np.float32)
    return None


def lay(image, file, x, y, long, rng):
    """วางของ 1 ชิ้นพร้อมเงา คืน (ภาพ, กรอบ) วางแล้วหลุดขอบมากคืนกรอบว่าง"""
    size = pinch.SIZE
    color, alpha, *_ = pinch.tilt(cv2.imread(file, cv2.IMREAD_UNCHANGED), size * long, rng, rng.uniform(0.75, 1))
    d = alpha.shape[0]
    x, y = int(x - d / 2), int(y - d / 2)
    shadow = cv2.GaussianBlur(alpha, (0, 0), rng.uniform(2, 8)) * rng.uniform(0.1, 0.8)
    far = int(size * long * 0.25)
    image, _ = pinch.scenes.put(image, np.zeros_like(color), shadow, x + rng.randint(-far, far), y + rng.randint(-far, far), [])
    image, full = pinch.scenes.put(image, color, alpha, x, y, [])
    ys, xs = np.nonzero(full > 0.5)
    if full.sum() < 0.7 * alpha.sum() or len(xs) < 40:
        return image, None
    return image, (xs.min() / size, ys.min() / size, (xs.max() + 1) / size, (ys.max() + 1) / size)


def make(job):
    split, number, table, files = job
    rng, noise, size = random.Random(f"small{split}{number}"), np.random.default_rng(number), pinch.SIZE
    image = None if rng.random() < CLOTH else empty_place(table, rng, size)
    image = cloth(rng, noise, size) if image is None else image
    lines, places = [], [(rng.uniform(0.38, 0.62), rng.uniform(0.38, 0.62)), (rng.choice([0.14, 0.86]), rng.uniform(0.15, 0.85))]
    for file, (x, y) in zip(files, places):
        image, box = lay(image, file, x * size, y * size, rng.uniform(*LONG) if x > 0.3 and x < 0.7 else rng.uniform(0.15, 0.25), rng)
        kind = int(os.path.basename(file)[:2])
        if box is None:
            return 0
        if kind != 99:          # ของที่ไม่รู้จัก ไม่ใส่ป้าย โมเดลจะได้เงียบ
            x1, y1, x2, y2 = box
            lines.append(f"{cd.SAME.get(kind, kind)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
    small = rng.randint(*PIXELS)
    image = np.clip(image, 0, 255).astype(np.uint8)
    image = cv2.resize(cv2.resize(image, (small, small), interpolation=cv2.INTER_AREA), (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    image = (image - 128) * rng.uniform(0.7, 1.15) + 128 + rng.uniform(-30, 30) + noise.normal(0, rng.uniform(0.5, 6), image.shape)
    name = f"{OUT}/{split}_small/%s/{number:05d}"
    cv2.imwrite(name % "images" + ".jpg", np.clip(image, 0, 255).astype(np.uint8), [1, rng.randint(55, 92)])
    with open(name % "labels" + ".txt", "w") as f:
        f.writelines(lines)
    return 1


def mix():
    """เขียนรายชื่อภาพที่ใช้สอน: ภาพใหม่ทั้งหมด กับภาพเดิมบางส่วน"""
    def files(name):
        return [f"{OUT}/train_{name}/images/{f}" for f in sorted(os.listdir(f"{OUT}/train_{name}/images")) if f.endswith(".jpg")]
    rng, old = random.Random(8), []
    for name, count in KEEP_OLD.items():
        some = rng.sample(files(name), min(len(files(name)), count * 2))
        old += (some if name in ("cd", "vr") else [f for f in some if cd.use_old(f)])[:count]
    print("ภาพใหม่", len(files("small")), "ภาพเดิม", len(old))
    with open(OUT + "/train_small.txt", "w", newline="\n") as f:
        f.write("\n".join(files("small") + old) + "\n")
    with open(ROOT + "/close62.yaml", encoding="utf-8") as f:
        names = f.read()
    with open(ROOT + "/close62_small.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"path: {OUT}\ntrain: train_small.txt\nval: val_small/images\ntest: test_small/images\n{names[names.index('names:'):]}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if os.path.exists(OUT + "/train_small"):
        raise SystemExit("มี train_small อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    for split, count in HOW_MANY.items():
        for part in ("images", "labels"):
            os.makedirs(f"{OUT}/{split}_small/{part}")
        real, drawn = {k: [] for k in SHARE}, {k: [] for k in SHARE}
        for folder in ("cutouts", "cutouts_main", "cutouts_cd"):
            for f in sorted(os.listdir(f"{ROOT}/{folder}/{split}")):
                file, kind = f"{ROOT}/{folder}/{split}/{f}", cd.SAME.get(int(f[:2]), int(f[:2]))
                if kind in SHARE and f[:-4] not in cd.bad[split].split() and not (kind == 13 and cd.is_white(cv2.imread(file, cv2.IMREAD_UNCHANGED))):
                    (drawn if f[3] == "k" else real)[kind].append(file)
        print(split, {k: (len(real[k]), len(drawn[k])) for k in SHARE}, flush=True)
        tables = [f"{ROOT}/components/{split}/images/{f}" for f in sorted(os.listdir(f"{ROOT}/components/{split}/images"))]
        rng, jobs = random.Random("small" + split), []

        def one():
            kind = rng.choices(list(SHARE), list(SHARE.values()))[0]
            return rng.choice(real[kind] if not drawn[kind] or real[kind] and rng.random() < REAL else drawn[kind])
        for i in range(count):
            jobs.append((split, i, rng.choice(tables), [one() for _ in range(2 if rng.random() < FRIEND else 1)]))
        with Pool(WORKERS) as pool:
            print(split, "ได้", sum(pool.imap_unordered(make, jobs, 20)), "ภาพ", flush=True)
    mix()
