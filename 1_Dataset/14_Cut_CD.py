"""
ทำรูปตัวเก็บประจุ ไดโอด และ DHT22 ให้ครบแบบ เพราะชุดเดิมมีไม่กี่ตัวซ้ำๆ กล้องจริงจึงไม่มั่นใจ

ตัวเก็บประจุ: กระป๋อง (อิเล็กโทรไลต์) เซรามิกแบน เซรามิกหลายชั้น (MLCC) ฟิล์ม
ไดโอด: พลาสติกดำ (1N4007 1N5408 1N5819) แก้วส้มแดง (1N4148 ซีเนอร์) แก้วใส (เจอร์เมเนียม)

วิธีใช้: python 14_Cut_CD.py   แล้วรัน 15_Make_CD.py
รูปจริง: Electronic Components (Kaggle aryaminus) คัดด้วยตา   ภาพ 3 มิติ: KiCad (CC BY-SA 4.0) และที่ต่อเองจากทรงกระบอก
"""
import glob
import importlib
import math
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

vr = importlib.import_module("12_Cut_VR")
box, disc = vr.box, vr.disc

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RAW = "D:/deep pro/Datasets/zip_cd"
OUT = "D:/deep pro/Datasets/cutouts_cd"
DIODE, CAN, FILM, CERAMIC, DHT, OTHER = 16, 13, 20, 38, 27, 99
REAL = {        # รูปจริงที่คัดด้วยตาแล้ว
    ("semiconductor-diode", DIODE): "009 036 038 071 099 115 128 191 211 215 235 277 379 417",
    ("Electrolytic-capacitor", CAN): "014 024 027 033 091 094 1120 1126 1128 1137 1149 1162 1218 1219 1226 1232 193 204 208 230 272 286 290 387 390 395 401 408 410 594 645 647 652 659 661 761 764 931 943",
    ("Electrolytic-capacitor", FILM): "1217", ("Bypass-capacitor", FILM): "019", ("Electrolytic-capacitor", CERAMIC): "458"}
OLD = "D:/deep pro/Datasets/cutouts"
BAD = {     # ดูด้วยตาแล้ว: ตัวแก้วหายเหลือแต่ขา หรือติดของอื่นมาด้วย
    "train": "60_001 60_002 60_003 60_005 60_006 60_008 60_009 60_013 60_014 60_017 60_021 60_023 60_024 60_025 60_026 60_027 60_033 60_035 60_037 60_039 60_040 60_042 38_003 38_007",
    "val": "60_000 60_004 60_005 60_010", "test": "60_001 60_002 60_007 60_010 60_011 60_b013 60_b014"}
TRIM = 3                # รูปไดโอดจริง 1 ใบ ตัดขาให้สั้นลงกี่แบบ เพราะตอนถือจริงนิ้วบังขา
SPLIT = {"train": 0.8, "val": 0.08, "test": 0.12}
RENDER = {"train": 320, "val": 24, "test": 40}      # ภาพ 3 มิติต่อชนิด
CODES = ["104", "103", "102", "101", "105", "224", "473", "223", "334", "471", "331", "22", "33", "474"]
WORKERS = 6

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

METAL = (185, 190, 195)
SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "7": "abc"}     # ตัวเลขแบบขีด


def turn(part, a):
    """หมุนชิ้นรอบแกน z"""
    p, f, c = part
    m = np.float32([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return p @ m.T, f, c


def move(part, x=0, y=0, z=0):
    return part[0] + np.float32([x, y, z]), part[1], part[2]


def write(code, y, z, height, color):
    """รหัสบนตัว ต่อจากขีดบางๆ วางที่ผิวด้านหน้า"""
    w, t, out = height * 0.55, height * 0.09, []
    for i, letter in enumerate(code):
        x = (i - (len(code) - 1) / 2) * w * 1.6
        lines = {"a": (-w / 2, 1, w / 2, 1), "g": (-w / 2, 0, w / 2, 0), "d": (-w / 2, -1, w / 2, -1), "f": (-w / 2, 0, -w / 2, 1), "e": (-w / 2, -1, -w / 2, 0), "b": (w / 2, 0, w / 2, 1), "c": (w / 2, -1, w / 2, 0)}
        for s in SEGMENTS[letter]:
            x1, y1, x2, y2 = lines[s]
            out.append(box(x + x1 - t, y + y1 * height / 2 - t, z, x + x2 + t, y + y2 * height / 2 + t, z + 0.02, color))
    return out


def ball(rx, ry, rz, color, n=20):
    """ก้อนมน แบนได้ตามแกน"""
    a, b = np.meshgrid(np.linspace(0, 2 * math.pi, n, endpoint=False), np.linspace(-math.pi / 2, math.pi / 2, n // 2))
    p = np.float32(np.c_[(np.cos(b) * np.cos(a)).ravel() * rx, np.sin(b).ravel() * ry, (np.cos(b) * np.sin(a)).ravel() * rz])
    f = []
    for i in range(n // 2 - 1):
        for j in range(n):
            q, r = i * n + j, i * n + (j + 1) % n
            f += [(q, r, q + n), (r, r + n, q + n)]
    return p, np.array(f), np.float32(color)


def legs(rng, gap, top, long, thick=0.25):
    out = []
    for s in (-1, 1):
        lean = rng.uniform(-0.12, 0.12)
        out.append(move(turn(disc(thick, -long * rng.uniform(0.75, 1), 0, METAL, 8), lean), s * gap / 2, top))
    return out


def ceramic(rng):
    """เซรามิกแบนกลม กับเซรามิกหลายชั้นแบบหยดน้ำ"""
    if rng.random() < 0.55:
        r = rng.uniform(2.2, 4.5)
        color = rng.choice([(60, 130, 205), (50, 110, 190), (85, 150, 215), (40, 90, 170), (170, 100, 30), (70, 130, 60)])
        thick, height = rng.uniform(0.9, 1.5), r
    else:
        r, height = rng.uniform(1.8, 2.8), rng.uniform(1.5, 2.6)
        color = rng.choice([(40, 170, 225), (60, 150, 215), (200, 130, 40), (50, 120, 200), (90, 185, 230)])
        thick = rng.uniform(1.0, 1.5)
    ink = rng.choice([(20, 20, 20), (30, 30, 60)])
    face = thick * 0.98
    code = rng.choice(CODES) if rng.random() < 0.8 else ""
    size = height * rng.uniform(0.45, 0.65)
    return [ball(r, height, thick, color)] + write(code, height * 0.1, face, size, ink) + legs(rng, rng.choice([2.5, 5]) * min(1, r / 3), -height * 0.7, rng.uniform(6, 22))


def can(rng):
    """กระป๋องอิเล็กโทรไลต์ มีแถบขั้วลบ"""
    r = rng.uniform(2, 5)
    h = r * rng.uniform(1.9, 3.6)
    skin = rng.choice([(35, 30, 30), (35, 30, 30), (90, 45, 25), (150, 90, 20), (190, 140, 60), (45, 45, 80), (50, 80, 30), (95, 50, 75)])
    stripe = rng.choice([(215, 215, 215), (180, 200, 205), (60, 180, 200)])
    parts = [disc(r, 0, h, skin), disc(r * 0.86, h, h + 0.05, (200, 203, 205)), disc(r * 0.8, -0.1, 0, (40, 40, 42))]
    n = 28
    a = np.linspace(-0.38, 0.38, 6) + rng.uniform(0, 6.28)
    p = np.float32([[math.cos(t) * r * 1.01, y, math.sin(t) * r * 1.01] for y in (0.1, h * 0.97) for t in a])
    parts.append((p, np.array([f for i in range(5) for f in ((i, i + 1, i + 6), (i + 1, i + 7, i + 6))]), np.float32(stripe)))
    for k in range(4):          # ขีดลบบนแถบ
        y = h * (0.15 + 0.22 * k)
        t = a[2:4]
        q = np.float32([[math.cos(v) * r * 1.02, u, math.sin(v) * r * 1.02] for u in (y, y + h * 0.1) for v in t])
        parts.append((q, np.array([(0, 1, 2), (1, 3, 2)]), np.float32(skin)))
    parts += [disc(r * 1.012, h * u, h * (u + 0.012), stripe, n) for u in ([0.93] if rng.random() < 0.4 else [])]
    return parts + legs(rng, r * rng.uniform(0.7, 1), 0, rng.choice([4, 12, 22]), 0.28)


def diode(rng):
    """พลาสติกดำแถบเงิน แก้วส้มแดงแถบดำ แก้วใส"""
    kind = rng.choices(["black", "glass", "clear", "blue"], [0.4, 0.4, 0.12, 0.08])[0]
    leg = rng.choice([rng.uniform(1.5, 6), rng.uniform(6, 22)])
    if kind == "black":
        r, h = rng.choice([(1.3, 5.0), (1.35, 4.8), (2.6, 9.0), (1.0, 4.2)])
        body, band, ends = rng.choice([(35, 33, 33), (55, 52, 52)]), rng.choice([(210, 212, 214), (170, 172, 175)]), None
        thick = 0.4 if r < 2 else 0.6
    else:
        r, h = rng.choice([(0.95, 3.8), (0.95, 4.0), (1.3, 4.6)])
        body = {"glass": rng.choice([(50, 105, 215), (60, 90, 190), (90, 140, 220)]), "clear": (190, 200, 200), "blue": (150, 110, 60)}[kind]
        band, thick = rng.choice([(25, 25, 25), (25, 25, 25), (60, 40, 30)]) if kind != "clear" else rng.choice([(40, 40, 170), (30, 30, 30), (60, 130, 50)]), 0.25
        ends = {"glass": (35, 40, 150), "clear": (150, 160, 165), "blue": (110, 80, 50)}[kind]
    parts = [disc(r, -h / 2, h / 2, body, 20), disc(r * 1.02, h * 0.24, h * 0.38, band, 20)]
    if ends:                    # ปลายโลหะข้างในหลอดแก้ว
        parts += [disc(r * 1.01, h * 0.40, h / 2, ends, 20), disc(r * 1.01, -h / 2, -h * 0.34, ends, 20)]
    for s in (1, -1):
        bend = rng.choice([0, 0, 0, rng.uniform(-0.5, 0.5)])
        parts.append(move(turn(disc(thick, 0, s * leg * rng.uniform(0.8, 1), METAL, 8) if s > 0 else disc(thick, -leg, 0, METAL, 8), bend), 0, s * h / 2 * 0.98))
    return parts


def trim(part, rng):
    """ตัดขาไดโอดให้สั้นลง หาตัวจากจุดที่อ้วนที่สุดใกล้กลางรูป ถ้าไม่อ้วนกว่าขาชัดๆ คืน None"""
    solid = part[..., 3] > 128
    thick = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.indices(solid.shape)
    h, w = solid.shape
    near = np.hypot(ys - h / 2, xs - w / 2) < 0.2 * max(h, w)
    y, x = np.unravel_index(int((cv2.GaussianBlur(thick, (0, 0), 2) * near).argmax()), thick.shape)
    ridge = thick[solid & (thick == cv2.dilate(thick, np.ones((3, 3))))]
    if thick[y, x] < 1.35 * np.median(ridge):
        return None
    r = int(max(thick[y, x] * rng.uniform(4, 9), 14))
    part = part[max(0, y - r):y + r, max(0, x - r):x + r]
    ys, xs = np.nonzero(part[..., 3] > 60)
    return part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def dht22(rng):
    """กล่องขาวมีช่องระบายอากาศ บางตัวมีแผ่นวงจรสีดำด้านหลัง"""
    white = tuple(v + rng.randint(-12, 8) for v in (232, 236, 238))
    parts = [box(-7.5, 0, 0, 7.5, 20, 7, white), box(-5.6, 20, 0, 5.6, 25, 2.5, white), disc(1.5, 0, 0.05, (50, 50, 50))]
    parts[2] = (parts[2][0][:, [0, 2, 1]] + np.float32([0, 22.6, 2.5]), parts[2][1], parts[2][2])      # รูแขวน
    for row in range(6):
        for col in range(5):
            x, y = -5.6 + col * 2.8, 3 + row * 2.7
            wide = 0.6 if col in (1, 2, 3) else 1.0
            parts.append(box(x - wide, y - 0.45, 7, x + wide, y + 0.45, 7.03, (60, 62, 65)))
    if rng.random() < 0.7:
        board = rng.choice([(35, 32, 32), (35, 32, 32), (120, 60, 25)])
        parts += [box(-7.6, -12, -1.6, 7.6, 18, 0, board), box(-3, -8, 0, 3, -5.5, 0.05, (150, 190, 205))]
        parts += [box(x - 0.3, -20, -1, x + 0.3, -11, -0.4, METAL) for x in (-2.5, 0, 2.5)]
    else:
        parts += [box(x - 0.25, -8, 1, x + 0.25, 0, 1.5, METAL) for x in (-3.8, -1.27, 1.27, 3.8)]
    return parts


def other(rng):
    """ของขาวหรือดำทรงคล้ายกันแต่ไม่ใช่อุปกรณ์ สอนให้เงียบ"""
    color = rng.choice([(235, 238, 240), (225, 228, 230), (200, 205, 210), (40, 40, 42), (120, 170, 200)])
    if rng.random() < 0.5 and color != (40, 40, 42):       # แท่งดำไม่มีขา ดูเหมือน C กระป๋องที่นิ้วบังขา ไม่ใช้
        r = rng.uniform(3, 6)
        return [disc(r, 0, r * rng.uniform(1.5, 4), color)] + ([disc(r * 0.7, -2, 0, color)] if rng.random() < 0.5 else [])
    a, b, c = rng.uniform(6, 10), rng.uniform(8, 26), rng.uniform(2, 8)
    return [box(-a, 0, 0, a, b, c, color)] + [box(-a * 0.7, b * u, c, a * 0.7, b * u + 0.8, c + 0.02, (90, 92, 95)) for u in rng.sample([0.2, 0.4, 0.6, 0.8], rng.randint(0, 3))]


SHAPES = {DIODE: diode, CAN: can, CERAMIC: ceramic, DHT: dht22, OTHER: other}


def draw(job):
    vr.OUT = OUT
    vr.rm065 = SHAPES.get(job[2])       # ใช้ตัววาดเดิม เปลี่ยนแค่รูปทรง
    vr.draw(job)


def kind_of(name):
    """ชื่อโมเดล KiCad -> เลขชนิด  ไม่ใช้แทนทาลัม (หน้าตาเหมือนเซรามิก) และ C_Radial (ชื่อเซรามิกแต่รูปเป็นกระป๋อง)"""
    if "Tantal" in name or name.startswith("C_Radial"):
        return None
    return DIODE if name.startswith("D_") else CAN if name.startswith("CP_") else FILM if name.startswith("C_Rect") else CERAMIC


if __name__ == "__main__":
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    for split in SPLIT:
        os.makedirs(f"{OUT}/{split}")
    for (folder, kind), names in REAL.items():
        for file in glob.glob(f"{RAW}/ary/{folder}/*"):
            number = "".join(c for c in os.path.basename(file) if c.isdigit())
            part = vr.read_and_cut(file) if number in names.split() else None
            if part is not None:
                split = random.Random(file).choices(list(SPLIT), list(SPLIT.values()))[0]
                k = min(1, 400 / max(part.shape[:2]))
                cv2.imwrite(f"{OUT}/{split}/{kind:02d}_a{number}.png", cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    for split in SPLIT:
        for folder in (OLD, OUT):
            for file in sorted(glob.glob(f"{folder}/{split}/*.png")):
                name = os.path.basename(file)[:-4]
                if name[:2] in ("16", "60") and name[3] not in "kt" and name not in BAD[split].split():
                    for i in range(TRIM):
                        part = trim(cv2.imread(file, cv2.IMREAD_UNCHANGED), random.Random(f"{file}{i}"))
                        if part is not None:
                            cv2.imwrite(f"{OUT}/{split}/16_t{'n' if folder == OUT else 'o'}{name[:2]}{name[3:]}{i}.png", part)
    models = {k: [] for k in (DIODE, CAN, FILM, CERAMIC)}
    for file in sorted(glob.glob(RAW + "/kicad/*.wrl")):
        if kind_of(os.path.basename(file)):
            models[kind_of(os.path.basename(file))].append(file.replace("\\", "/"))
    seed, jobs = 50000, []
    for split, count in RENDER.items():
        for kind in (DIODE, CAN, FILM, CERAMIC, DHT, OTHER):
            for i in range(count if kind != FILM else count // 3):
                seed += 1
                own = kind in SHAPES and (kind not in models or i % 3 < 2)       # 2 ใน 3 ต่อเอง
                jobs.append((split, i, kind, None if own else models[kind][seed % len(models[kind])], seed))
    with Pool(WORKERS) as pool:
        pool.map(draw, jobs, 10)
    print("ภาพ 3 มิติ", len(jobs))
