"""
ตัดรูป R ปรับค่าได้หลายแบบ (วอลลุ่ม สไลด์ ทริมพอต) เพราะชุดเดิมมีวอลลุ่มแบบเดียวกับทริมพอตแบบเดียว ตัวแบบอื่นจึงตอบผิด

วิธีใช้: python 12_Cut_VR.py   แล้วดูรูปด้วยตา ย้ายรูปที่ผิดไปโฟลเดอร์ dropped จากนั้นรัน 13_Make_VR.py
รูปจริง: Electronic Components (Kaggle aryaminus), ชุด raw_recognizer, Wikimedia Commons (ที่มาทีละรูปอยู่ใน sources.csv)
ภาพ 3 มิติ: โมเดลของ KiCad (CC BY-SA 4.0) หมุนดูได้ทุกมุม ส่วน RM065 ไม่มีให้โหลด จึงต่อเองจากกล่องกับทรงกระบอก
"""
import glob
import importlib
import math
import os
import random
import re
from multiprocessing import Pool

import cv2
import numpy as np

web = importlib.import_module("8_Cut_Web")

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RAW = "D:/deep pro/Datasets/zip_vr"
OUT = "D:/deep pro/Datasets/cutouts_vr"
POT, TRIM, LDR = 57, 58, 36         # เลขชนิด: วอลลุ่ม ทริมพอต LDR
OTHER = 99              # ของที่หน้าตาคล้ายอุปกรณ์แต่เราไม่รู้จัก สอนให้เงียบ ไม่ตอบมั่ว
SOURCES = [(RAW + "/ary/potentiometer", POT, "a"), (RAW + "/ary/rheostat", POT, "h"), ("D:/deep pro/Datasets/raw_recognizer/potentiometer", POT, "r"),
           (RAW + "/wiki/pot_*", POT, "w"), (RAW + "/wiki/trim_*", TRIM, "w"), (RAW + "/wiki/ldr_*", LDR, "w"),
           ("D:/deep pro/Datasets/raw_recognizer/connector", OTHER, "c"), ("D:/deep pro/Datasets/raw_recognizer/battery_holder", OTHER, "b"),
           (RAW + "/ary/attenuator", OTHER, "t"), (RAW + "/ary/omni-directional-antenna", OTHER, "n")]
SPLIT = {"train": 0.8, "val": 0.08, "test": 0.12}
RENDER = {"train": 420, "val": 30, "test": 50}      # ภาพ 3 มิติต่อชนิด
CODES = ["101", "102", "103", "104", "105", "201", "202", "203", "204", "501", "502", "503", "504"]
WORKERS = 5
# ดูด้วยตาแล้ว: รูปที่ไม่ใช่ของ มีหลายชิ้น หรือตัวใหญ่แบบห้องแล็บ ไม่ใช้
DROP = set("a225 a137 a218 a363 a367 a142 a314 a528 a134 h165 h155 h020 h077 h088 h108 h123 h137 h115 r0023 r0082 r0059 r0066 r0084 r0102 r0127 r0132 r0040 r0037 r0103 r0021 r0109 r0061 w108854655 w108881113 w108882223 w108882227 w55447652 w78871550 w85561977 w90727677".split())
# อยู่ในกองวอลลุ่ม แต่จริงๆ เป็นทริมพอต
IS_TRIM = set("a023 a147 a169 a232 a260 a269 a464 a588 a592 r0006 r0012 r0046 r0087 r0118 w23284042".split())

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def read_and_cut(file):
    image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    if "/ary/" in file.replace("\\", "/") and w > 1.7 * h:       # ชุดนี้ถูกบีบให้แบนมา คืนสัดส่วน 4:3
        image = cv2.resize(image, (w, int(w * 0.75)), interpolation=cv2.INTER_CUBIC)
    k = min(1, 700 / max(image.shape[:2]))
    return web.cut(cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))


def read_wrl(file):
    """อ่านโมเดล 3 มิติ คืน [(จุด, หน้าสามเหลี่ยม, สี)]"""
    text = open(file, encoding="utf-8", errors="ignore").read()
    colors = {}
    for name, body in re.findall(r"DEF\s+(\S+)\s+Material\s*\{(.*?)\}", text, re.S):
        if m := re.search(r"diffuseColor\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", body):
            colors[name] = np.float32([m[3], m[2], m[1]]) * 255
    shapes = []
    for block in text.split("IndexedFaceSet")[1:]:
        index = re.search(r"coordIndex\s*\[(.*?)\]", block, re.S)
        point = re.search(r"point\s*\[(.*?)\]", block, re.S)
        use = re.search(r"USE\s+([^\s}]+)", block)
        if index and point:
            faces = np.array(re.findall(r"-?\d+", index[1]), int)
            faces = faces[faces >= 0].reshape(-1, 3)
            points = np.array(re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", point[1]), np.float32).reshape(-1, 3)
            shapes.append((points, faces, colors.get(use[1] if use else "", np.float32([90, 90, 90]))))
    return shapes


def box(x1, y1, z1, x2, y2, z2, color):
    p = np.float32([[x, y, z] for x in (x1, x2) for y in (y1, y2) for z in (z1, z2)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return p, np.array(f), np.float32(color)


def disc(radius, y1, y2, color, n=28, notch=0.0):
    """ทรงกระบอกแกน y"""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.c_[np.cos(a) * radius, np.zeros(n), np.sin(a) * radius]
    p = np.float32(np.r_[ring + [0, y1, 0], ring + [0, y2, 0], [[0, y1, 0], [0, y2, 0]]])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, i + n, j), (j, i + n, j + n), (2 * n, i, j), (2 * n + 1, j + n, i + n)]
    return p, np.array(f), np.float32(color)


def rm065(rng):
    """ทริมพอตเล็กสีฟ้า หน้าหมุนสีขาว มีร่องกากบาท ขา 3 ขา"""
    blue = rng.choice([(200, 110, 20), (170, 80, 10), (215, 140, 50), (120, 60, 20)])
    white, metal = (225, 230, 232), (185, 190, 195)
    slot = (95, 95, 100)
    parts = [box(-3.3, 0, -3.5, 3.3, 2.2, 3.3, blue), disc(2.9, 2.2, 4.0, white), box(-1.9, 4.0, -0.35, 1.9, 4.06, 0.35, slot), box(-0.35, 4.0, -1.5, 0.35, 4.07, 1.5, slot)]
    if rng.random() < 0.5:      # ขาออกข้าง
        parts += [box(-2.8, 0.4, -7.5, -2.1, 0.8, -3.4, metal), box(2.1, 0.4, -7.5, 2.8, 0.8, -3.4, metal), box(-0.4, 0.4, 3.2, 0.4, 0.8, 7.5, metal)]
    else:                       # ขาลงล่าง
        parts += [box(-2.8, -4.5, -3.0, -2.1, 0, -2.6, metal), box(2.1, -4.5, -3.0, 2.8, 0, -2.6, metal), box(-0.4, -4.5, 2.4, 0.4, 0, 2.8, metal)]
    return parts


def draw(job):
    """ถ่ายโมเดล 1 มุม ได้รูปพื้นใส"""
    split, number, kind, file, seed = job
    rng = random.Random(seed)
    shapes = rm065(rng) if file is None else read_wrl(file)
    every = np.vstack([p for p, f, c in shapes])
    middle = (every.max(0) + every.min(0)) / 2
    size = np.linalg.norm(every.max(0) - every.min(0))
    q = np.random.default_rng(seed).normal(size=4)
    a, b, c, d = q / np.linalg.norm(q)
    turn = np.float32([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)], [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)], [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]])
    side, far = 720, 3.2 * size
    light = np.float32([rng.uniform(-1, 1), rng.uniform(0.2, 1), rng.uniform(0.4, 1.2)])
    light /= np.linalg.norm(light)
    tint = np.float32([rng.uniform(0.85, 1.15) for _ in range(3)])
    flats = []
    for points, faces, color in shapes:
        p = (points - middle) @ turn.T
        t = p[faces]
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(normal, axis=1) + 1e-9
        normal = normal / area[:, None] * np.where(normal[:, 2:] < 0, -1, 1)     # หันหน้าหากล้องเสมอ
        shine = np.clip(normal @ light, 0, 1)
        flash = np.clip((normal * (light + [0, 0, 1]) / np.linalg.norm(light + [0, 0, 1])).sum(1), 0, 1) ** 40
        colors = np.clip(color * tint * (0.42 + 0.7 * shine[:, None]) + 70 * flash[:, None], 0, 255)
        scale = side * 0.92 / size * far / (far - t[..., 2])
        flats.append((t[..., 2].mean(1), np.dstack([t[..., 0] * scale + side / 2, side / 2 - t[..., 1] * scale]), colors))
    depth, flat, colors = (np.concatenate(v) for v in zip(*flats))
    image, mask = np.zeros((side, side, 3), np.uint8), np.zeros((side, side), np.uint8)
    for i in np.argsort(depth):
        shape = np.round(flat[i] * 8).astype(np.int32)
        cv2.fillConvexPoly(image, shape, colors[i].tolist(), shift=3)
        cv2.polylines(image, [shape], True, colors[i].tolist(), 1, shift=3)
        cv2.fillConvexPoly(mask, shape, 255, shift=3)
    # รหัสค่าบนหน้าใหญ่ของก้อนสี่เหลี่ยม
    if kind == TRIM and file and "32" in file and rng.random() < 0.8:
        skin = max(shapes, key=lambda s: np.linalg.norm(np.cross(s[0][s[1]][:, 1] - s[0][s[1]][:, 0], s[0][s[1]][:, 2] - s[0][s[1]][:, 0]), axis=1).sum())[2]
        body = np.vstack([p for p, f, c in shapes if (c == skin).all()])        # ทุกหน้าที่สีเดียวกับตัว
        low, high = body.min(0), body.max(0)
        thin = int(np.argmin(high - low))
        u, v = [i for i in range(3) if i != thin]
        end = high[thin] if turn[2, thin] > 0 else low[thin]
        if abs(turn[2, thin]) > 0.25:
            corners = np.zeros((4, 3), np.float32)
            corners[:, thin] = end
            corners[:, u], corners[:, v] = [low[u], high[u], high[u], low[u]], [low[v], low[v], high[v], high[v]]
            p = (corners - middle) @ turn.T
            scale = side * 0.92 / size * far / (far - p[:, 2])
            goal = np.float32(np.c_[p[:, 0] * scale + side / 2, side / 2 - p[:, 1] * scale])
            if cv2.contourArea(goal, True) < 0:         # ไม่ให้ตัวหนังสือกลับด้าน
                goal = goal[[1, 0, 3, 2]]
            label = np.zeros((200, 200), np.uint8)
            cv2.putText(label, rng.choice(["W", "3296", "BOURNS", ""]), (25, 75), 0, 1.0, 255, 2, cv2.LINE_AA)
            cv2.putText(label, rng.choice(CODES), (40, 140), 0, 1.6, 255, 3, cv2.LINE_AA)
            ink = cv2.warpPerspective(label, cv2.getPerspectiveTransform(np.float32([[0, 0], [200, 0], [200, 200], [0, 200]]), goal), (side, side))[..., None] / 255 * 0.7
            image = (image * (1 - ink) + rng.choice([20, 230]) * ink).astype(np.uint8)
    red = (image[..., 2] > 100) & (image[..., 0] < 60) & (image[..., 1] < 70)
    if kind == LDR and red.sum() > 0.2 * (mask > 0).sum():      # โมเดลทาด้านหลังเป็นสีแดง ของจริงไม่ใช่
        return
    ys, xs = np.nonzero(mask)
    part = np.dstack([image, mask])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = 400 / max(part.shape[:2])
    cv2.imwrite(f"{OUT}/{split}/{kind:02d}_k{number}.png", cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    for split in SPLIT:
        os.makedirs(f"{OUT}/{split}")
    os.makedirs(OUT + "/dropped")
    with Pool(WORKERS) as pool:
        shapes, colors = [], []
        for source, kind, mark in SOURCES:
            files = sorted(f for f in glob.glob(source if "*" in source else source + "/*") if f.lower().endswith((".jpg", ".png", ".jpeg", ".webp")))
            count = 0
            for file, part in zip(files, pool.imap(read_and_cut, files, 10)):
                if part is None:
                    continue
                shape, color = web.look(part[..., :3])
                if shapes and ((np.unpackbits(np.array(shapes) ^ shape, axis=1).sum(1) < 7) & (np.abs(np.array(colors) - color).mean((1, 2, 3)) < 8)).any():
                    continue            # คล้ายรูปที่มีแล้ว
                shapes.append(shape)
                colors.append(color)
                split = random.Random(file).choices(list(SPLIT), list(SPLIT.values()))[0]
                split = "test" if mark == "w" and kind == TRIM else split       # ทริมพอตจากวิกิเก็บไว้สอบอย่างเดียว
                k = min(1, 400 / max(part.shape[:2]))
                name = mark + re.sub(r"\D", "", os.path.basename(file))
                if name in DROP:
                    continue
                cv2.imwrite(f"{OUT}/{split}/{TRIM if name in IS_TRIM else kind:02d}_{name}.png", cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
                count += 1
            print(source, "ใช้ได้", count, "จาก", len(files), flush=True)
        models = {TRIM: sorted(glob.glob(RAW + "/kicad/Potentiometer_*.wrl")), LDR: sorted(glob.glob(RAW + "/kicad/R_LDR_*.wrl"))}
        seed, jobs = 0, []
        for split, count in RENDER.items():
            for kind, files in models.items():
                for i in range(count if kind == TRIM else count // 3):
                    seed += 1
                    file = None if kind == TRIM and i % 5 < 2 else files[seed % len(files)]     # 2 ใน 5 เป็น RM065
                    jobs.append((split, i, kind, file, seed))
        pool.map(draw, jobs, 10)
        print("ภาพ 3 มิติ", len(jobs))
