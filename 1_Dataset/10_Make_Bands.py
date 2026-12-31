"""
ทำชุดภาพสอนอ่านแถบสีของตัวต้านทาน (โมเดล 2) มี 2 ส่วน
    1. รูปถ่าย R จริงพร้อมเฉลย ครอปหลายระยะ
    2. R ที่วาดขึ้น รู้สีแน่นอน ใส่นิ้วบังและทำให้ภาพนุ่มเหมือนกล้องโน้ตบุ๊ก เพราะรูปจริงมีแต่ภาพคมบนโต๊ะ

วิธีใช้: python 10_Make_Bands.py
ข้อมูล: Jaymarks (CC BY 4.0) https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1
      เฉลยที่ตรวจแก้แล้ว วิธีแบ่งชุดตามตัว R และรูปถ่ายเพิ่ม (CC BY 4.0) https://github.com/ludovic-git/coen6314-resistor-reader-public
R ตัวเดียวกันไม่ข้ามชุด train / val / test
"""
import csv
import glob
import importlib
import math
import os
import random
import sys
import zipfile
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, "../4_App")
import ohm

pinch = importlib.import_module("9_Make_Pinch")

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ROOT = "D:/deep pro/Datasets"
RAW = ROOT + "/raw_bands/data"
OUT = ROOT + "/bands2"      # รอบแรกใช้ชื่อ bands สีเพี้ยนน้อยกว่านี้ และรูปมือถือออกแค่ 3 เท่า
SIZE = 320
OWN_TIMES = 10          # รูปมือถือมีน้อยแต่แสงหลากหลาย ให้ออกบ่อยกี่เท่า
REAL = {"train": 6000, "val": 300}      # รูปจริง ครอปซ้ำหลายแบบ
DRAWN = {"train": 4500, "val": 200, "test": 400}
WORKERS = 5
NAMES = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey", "white", "gold", "silver"]
# สีแบบ BGR ของแถบ แต่ละภาพจะเพี้ยนไปจากนี้เล็กน้อย
PAINT = {"black": (28, 26, 26), "brown": (28, 48, 95), "red": (38, 32, 185), "orange": (25, 95, 225), "yellow": (30, 200, 235), "green": (65, 125, 45),
         "blue": (165, 75, 30), "violet": (140, 55, 110), "grey": (130, 130, 130), "white": (235, 235, 235), "gold": (60, 135, 175), "silver": (185, 188, 190)}
BODY = [(205, 165, 85), (190, 140, 60), (215, 185, 120), (160, 110, 45), (150, 185, 215), (125, 165, 200), (110, 150, 190), (150, 175, 130)]    # ฟ้า และครีม

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def load_real(split):
    """[(ไฟล์หรือชื่อใน zip, [(สี, จุดมุม)...])]"""
    bands = defaultdict(list)
    for folder in ("jaymarks", "own_photos"):
        with open(f"{RAW}/processed/{folder}/bands.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] == split and r["polygon"]:
                    bands[folder, r["id"]].append((r["colour"], [float(v) for v in r["polygon"].split()]))
    with open(f"{RAW}/processed/jaymarks/metadata.csv", encoding="utf-8") as f:
        names = {r["id"]: r["original_name"] for r in csv.DictReader(f)}
    with zipfile.ZipFile(glob.glob(RAW + "/raw/*.zip")[0]) as z:
        inside = {n.split("/")[-1].split("_jpg.rf")[0]: n for n in z.namelist() if n.endswith(".jpg")}
    return [(inside[names[i]] if folder == "jaymarks" else f"{RAW}/processed/own_photos/images/{split}/{i}.png", b) for (folder, i), b in sorted(bands.items())
            if folder != "jaymarks" or names[i] in inside]


def read_real(name):
    if name.endswith(".png"):
        return cv2.imread(name)
    with zipfile.ZipFile(glob.glob(RAW + "/raw/*.zip")[0]) as z:
        return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)


def save(split, kind, number, image, boxes, rng):
    cv2.imwrite(f"{OUT}/{split}/images/{kind}_{number:05d}.jpg", image, [1, rng.randint(60, 95)])
    with open(f"{OUT}/{split}/labels/{kind}_{number:05d}.txt", "w") as f:
        for color, x1, y1, x2, y2 in boxes:
            f.write(f"{NAMES.index(color)} {(x1 + x2) / 2 / SIZE:.6f} {(y1 + y2) / 2 / SIZE:.6f} {(x2 - x1) / SIZE:.6f} {(y2 - y1) / SIZE:.6f}\n")


def bad_light(image, rng):
    """แสงเพี้ยนแบบกล้องมือถือและหลอดไฟในห้อง สีรวม ความสด ความสว่าง และภาพหยาบ"""
    if rng.random() < 0.7:
        warm, tint = rng.uniform(-0.3, 0.3), rng.uniform(-0.12, 0.12)
        image = image * [1 - warm, 1 + tint, 1 + warm]
        gray = image.mean(2, keepdims=True)
        image = gray + (image - gray) * rng.uniform(0.6, 1.6)
        image = 255 * np.clip(image / 255, 0, 1) ** rng.uniform(0.65, 1.4)
    if rng.random() < 0.35:
        small = rng.randint(70, 170)
        image = cv2.resize(cv2.resize(image.astype(np.float32), (small, small), interpolation=cv2.INTER_AREA), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return image


def real(job):
    split, number, name, bands = job
    rng, noise = random.Random(f"{split}{number}"), np.random.default_rng(number)
    image = read_real(name)
    H, W = image.shape[:2]
    points = [np.float32(p).reshape(-1, 2) * [W, H] for _, p in bands]
    every = np.concatenate(points)
    center, length = (every.min(0) + every.max(0)) / 2, np.ptp(every, 0).max()
    k = SIZE * rng.uniform(0.3, 0.8) / max(length, 8)
    turn = rng.uniform(-180, 180) if rng.random() < 0.5 else rng.uniform(-15, 15)
    move = cv2.getRotationMatrix2D(center.tolist(), turn, k)
    move[:, 2] += [SIZE * rng.uniform(0.42, 0.58) - center[0], SIZE * rng.uniform(0.42, 0.58) - center[1]]
    image = cv2.warpAffine(image, move, (SIZE, SIZE), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    boxes = []
    for (color, _), p in zip(bands, points):
        p = p @ move[:, :2].T + move[:, 2]
        # กล่องตั้งตรงเดิม พอหมุนแล้วจะใหญ่เกินจริง หดเข้าหาจุดกลางตามมุมที่หมุน
        a = abs(math.sin(math.radians(2 * turn)))
        middle = p.mean(0)
        p = middle + (p - middle) * (1 - 0.3 * a)
        (x1, y1), (x2, y2) = np.clip(p.min(0), 0, SIZE), np.clip(p.max(0), 0, SIZE)
        if x2 - x1 > 3 and y2 - y1 > 3:
            boxes.append((color, x1, y1, x2, y2))
    image = bad_light(image.astype(np.float32), rng)
    image = pinch.soft_camera(image, rng, noise) if rng.random() < 0.5 else np.clip(image, 0, 255).astype(np.uint8)
    save(split, "real", number, image, boxes, rng)
    return 1


def pick_colors(rng):
    """สุ่มสีให้เป็นค่าที่มีขายจริง ครึ่งหนึ่งสุ่มสีอิสระ เพื่อให้สีหายากได้เรียนเท่ากัน"""
    if rng.random() < 0.5:
        plain = NAMES[:10]
        return [rng.choice(plain[1:])] + [rng.choice(plain) for _ in range(rng.choice([1, 2, 2]))] + [rng.choice(NAMES), rng.choice(["gold", "brown", "silver", "red", "brown"])]
    ways = ohm.bands_for(rng.choice(ohm.E24) * 10.0 ** rng.randint(0, 5))
    return ways[0] if rng.random() < 0.4 else ways[-1]


def draw(rng, noise):
    """วาด R แนวนอน คืน (ภาพพื้นใส, แผ่นบอกแถบ 1..n, สีเรียงซ้ายไปขวา)"""
    colors = pick_colors(rng)
    L, T = 400, rng.randint(110, 165)
    H = T + 40
    xx = np.arange(L, dtype=np.float32)
    bulge, end = rng.uniform(0.0, 0.22), rng.uniform(0.17, 0.28)        # หัวท้ายป่อง
    u = np.minimum(xx, L - 1 - xx) / L
    half = T / 2 * (1 - bulge * (1 / (1 + np.exp(-(u - end) * 60))))
    half *= np.sqrt(np.clip(1 - np.clip(1 - u / 0.07, 0, 1) ** 2, 0, 1))
    yy = np.arange(H, dtype=np.float32)[:, None] - H / 2
    r = yy / np.maximum(half, 1)
    alpha = np.clip((half - np.abs(yy)) / 1.5, 0, 1)
    body = np.float32(rng.choice(BODY)) * rng.uniform(0.7, 1.2)
    image = np.ones((H, L, 3), np.float32) * body
    marks = np.zeros((H, L), np.uint8)
    n, width = len(colors), L * rng.uniform(0.045, 0.085)
    first = L * rng.uniform(0.09, 0.16)
    last = L * rng.uniform(0.84, 0.91)
    gap = rng.uniform(1.0, 1.7)                                         # แถบสุดท้ายห่างกว่า
    step = (last - first) / (n - 2 + gap)
    where = [first + step * i for i in range(n - 1)] + [last]
    for i, (c, x) in enumerate(zip(colors, where)):
        w = width * rng.uniform(0.9, 1.15) * (rng.uniform(1, 1.5) if i == n - 1 else 1)
        cover = np.clip(w / 2 - np.abs(xx - x - 0.03 * rng.uniform(-1, 1) * r[:, :] * T), 0, 1)
        color = np.float32(PAINT[c]) * rng.uniform(0.8, 1.2) + [rng.uniform(-14, 14) for _ in range(3)]
        layer = np.ones((H, L, 1), np.float32) * color
        if c in ("gold", "silver"):
            layer *= 1 + 0.25 * np.cos(r * rng.uniform(2, 5) + rng.uniform(0, 6))[..., None]
        image = image * (1 - cover[..., None]) + layer * cover[..., None]
        marks[(cover > 0.5) & (alpha > 0.5)] = i + 1
    shade = np.sqrt(np.clip(1 - np.clip(r + rng.uniform(-0.3, 0.3), -1, 1) ** 2, 0, 1)) * rng.uniform(0.3, 0.6)
    image = image * (1.05 - shade.max() + shade)[..., None]
    shine = np.exp(-((r - rng.uniform(-0.5, 0.2)) / rng.uniform(0.06, 0.2)) ** 2) * rng.uniform(0, 130)
    image += shine[..., None]
    if rng.random() < 0.5:                                              # กลับด้าน
        image, alpha, marks, colors = image[:, ::-1], alpha[:, ::-1], marks[:, ::-1], colors
    return np.clip(image, 0, 255), alpha, marks.copy(), colors


def drawn(job):
    split, number, bg_file, hand_file = job
    rng, noise = random.Random(f"d{split}{number}"), np.random.default_rng(number + 10 ** 6)
    bg = cv2.imread(bg_file)
    side = int(min(bg.shape[:2]) * rng.uniform(0.15, 0.7))
    x, y = rng.randint(0, bg.shape[1] - side), rng.randint(0, bg.shape[0] - side)
    image = cv2.GaussianBlur(cv2.resize(bg[y:y + side, x:x + side], (SIZE, SIZE)).astype(np.float32), (0, 0), rng.uniform(1, 6))
    if rng.random() < 0.3:
        image = image * 0.2 + rng.uniform(150, 215)
    part, alpha, marks, colors = draw(rng, noise)
    h, w = alpha.shape
    long_side = SIZE * rng.uniform(0.35, 0.9)
    squash = rng.uniform(0.55, 1) if rng.random() < 0.4 else 1
    k = long_side / w
    angle = rng.uniform(0, 2 * math.pi)
    axis = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-axis[1], axis[0]])
    center = np.array([rng.uniform(0.4, 0.6), rng.uniform(0.4, 0.6)]) * SIZE
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    near = rng.uniform(0.85, 1.15)                                      # ปลายที่ใกล้กล้องใหญ่กว่า
    moved = np.float32([center + axis * sx * w * k * squash / 2 + across * sy * h * k / 2 * s
                        for sx, sy, s in ((-1, -1, near), (1, -1, 1 / near), (1, 1, 1 / near), (-1, 1, near))])
    for sx in (-1, 1):                                                  # ขา
        a, b = center + axis * sx * w * k * squash * 0.45, center + axis * sx * SIZE * rng.uniform(0.4, 0.9)
        metal = rng.uniform(110, 215)
        cv2.line(image, tuple(map(int, a)), tuple(map(int, b)), (metal, metal, metal), max(2, int(h * k * rng.uniform(0.1, 0.2))), cv2.LINE_AA)
    move = cv2.getPerspectiveTransform(corners, moved)
    warp = lambda m, how=cv2.INTER_AREA: cv2.warpPerspective(m, move, (SIZE, SIZE), flags=how)
    alpha = warp(alpha.astype(np.float32), cv2.INTER_LINEAR)
    image = pinch.scenes.blend(image, warp(part.astype(np.float32), cv2.INTER_LINEAR), alpha)
    marks = warp(marks, cv2.INTER_NEAREST)
    full = np.bincount(marks.ravel(), minlength=len(colors) + 1)

    skin = pinch.skin(hand_file) * rng.uniform(0.8, 1.2)
    for end in ([-1, 1] if rng.random() < 0.25 else [rng.choice([-1, 1])] if rng.random() < 0.65 else []):
        tip = center + axis * end * w * k * squash * rng.uniform(0.38, 0.62)
        f_color, f_alpha = pinch.finger(tip, math.atan2(*(axis * end)[::-1]) + rng.uniform(-0.9, 0.9), rng.uniform(60, 150), skin, rng, noise)
        image = pinch.scenes.blend(image, f_color, f_alpha)
        marks[f_alpha > 0.5] = 0
    boxes = []
    for i, color in enumerate(colors):
        ys, xs = np.nonzero(marks == i + 1)
        if len(xs) > max(12, 0.45 * full[i + 1]):
            boxes.append((color, xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    image = bad_light(image, rng)
    save(split, "drawn", number, pinch.soft_camera(image, rng, noise), boxes, rng)
    return 1


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    backgrounds = pinch.scenes.backgrounds()
    for split in ("train", "val", "test"):
        os.makedirs(f"{OUT}/{split}/images")
        os.makedirs(f"{OUT}/{split}/labels")
        hands = sorted(glob.glob(f"{ROOT}/hands/{split}/*"))
        with Pool(WORKERS) as pool:
            if split in REAL:
                photos = load_real(split)
                own = [p for p in photos if p[0].endswith(".png")]
                photos = photos + own * (OWN_TIMES - 1)                               # รูปถ่ายเพิ่มมีน้อย ให้ออกบ่อยขึ้น
                jobs = [(split, i, *photos[i % len(photos)]) for i in range(REAL[split])]
                print(split, "รูปจริง", sum(pool.imap_unordered(real, jobs, 20)), "จาก", len(set(p[0] for p in photos)), "รูป", flush=True)
            jobs = [(split, i, backgrounds[split][i % len(backgrounds[split])], hands[i % len(hands)]) for i in range(DRAWN[split])]
            print(split, "วาด", sum(pool.imap_unordered(drawn, jobs, 20)), flush=True)
    with open(ROOT + "/bands2.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\nnames: {NAMES}\n")
