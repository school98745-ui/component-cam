"""
วาดสายจัมเปอร์ (ชนิดที่ 62) เป็นรูปพื้นใส เพราะหารูปจริงที่ใช้ได้ไม่พอ
    แผงสาย  สายสีเรียงติดกัน หัวดำ มีเข็มหรือไม่มีเข็ม
    สายแยก  สายโค้งๆ 1-6 เส้น หัวดำสองข้าง

วิธีใช้: python 7_Draw_Wires.py   แล้วสร้างฉากด้วย python 5_Make_Scenes.py wires
รูปพวกนี้วาดด้วยโค้ด ไม่ใช่ภาพถ่าย คะแนนจากรูปพวกนี้จึงบอกไม่ได้ว่าใช้กับสายจริงได้แค่ไหน
"""
import os
import random

import cv2
import numpy as np

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

OUT = "D:/deep pro/Datasets/cutouts_wires"
HOW_MANY = {"train": 500, "val": 60, "test": 60}
NUMBER = 61             # เลขชนิด ต่อจาก 61 ชนิดเดิม (0-60)
# สีสายเรียงแบบสายแพ (B, G, R)
COLORS = [(35, 35, 35), (235, 235, 235), (150, 150, 150), (150, 60, 120), (190, 90, 30), (70, 140, 40), (40, 210, 245), (30, 120, 240), (40, 40, 210), (40, 65, 110)]

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def shade(color, across):
    """สายกลม กลางสว่าง ขอบมืด  across = -1 ถึง 1 ตามความกว้างสาย"""
    light = 0.55 + 0.55 * np.sqrt(np.clip(1 - across ** 2, 0, 1))
    return np.clip(np.array(color) * light[..., None] + 35 * np.exp(-((across + 0.25) / 0.2) ** 2)[..., None], 0, 255)


def ribbon(rng):
    """แผงสาย มองตรงๆ แล้วดัดให้โค้งเล็กน้อย"""
    n, wide = rng.randint(4, 40), rng.randint(10, 18)
    W, wires = n * wide, rng.randint(150, 600)
    head, pin = int(wide * rng.uniform(4, 6)), int(wide * rng.uniform(2, 3.5))
    ends = rng.choice([1, 2, 2])
    H = wires + ends * (head + pin)
    image = np.zeros((H, W, 4), np.float32)
    first, step = rng.randrange(10), rng.choice([1, -1])
    male = [rng.random() < 0.6, rng.random() < 0.6]
    across = (np.arange(wide) + 0.5) / wide * 2 - 1
    for i in range(n):
        x = i * wide
        body = slice(pin + head, H if ends == 1 else H - pin - head)
        image[body, x:x + wide, :3] = shade(COLORS[(first + step * i) % 10], across)[None]
        image[body, x:x + wide, 3] = 255
        for end in range(ends):
            up = rng.randint(-wide // 3, wide // 3)             # หัวแต่ละอันเหลื่อมกันนิดหน่อย
            top = pin + up if end == 0 else H - pin - head + up
            image[max(0, top):top + head, x:x + wide - 1, :3] = rng.uniform(18, 55) + 14 * (1 - across[:wide - 1, None] ** 2)
            image[max(0, top):top + head, x:x + wide, 3] = 255
            if male[end]:
                a, b = (max(0, top - pin), max(0, top)) if end == 0 else (top + head, min(H, top + head + pin))
                m = max(1, wide // 6)
                image[a:b, x + wide // 2 - m:x + wide // 2 + m, :3] = rng.uniform(140, 230)
                image[a:b, x + wide // 2 - m:x + wide // 2 + m, 3] = 255
    # ดัดให้โค้ง
    pad = int(H * 0.12) + 4
    image = cv2.copyMakeBorder(image, 4, 4, pad, pad, cv2.BORDER_CONSTANT)
    y = np.linspace(0, 1, image.shape[0], dtype=np.float32)
    bend = rng.uniform(-1, 1) * pad * 0.9 * np.sin(np.pi * y * rng.uniform(0.5, 1.6))
    xx, yy = np.meshgrid(np.arange(image.shape[1], dtype=np.float32), np.arange(image.shape[0], dtype=np.float32))
    return cv2.remap(image, xx + bend[:, None].astype(np.float32), yy, cv2.INTER_LINEAR)


def loose(rng):
    """สายแยกเป็นเส้น โค้งๆ ปลายมีหัวดำกับเข็ม"""
    S, wide = 640, rng.randint(9, 15)
    image = np.zeros((S, S, 4), np.float32)
    a0, b0 = np.array([rng.uniform(70, 200), rng.uniform(70, 570)]), np.array([rng.uniform(440, 570), rng.uniform(70, 570)])
    for color in rng.sample(COLORS, rng.randint(1, 6)):
        jitter = lambda d: np.array([rng.uniform(-d, d), rng.uniform(-d, d)])
        p = [a0 + jitter(45), a0 + jitter(170) + [130, 0], b0 + jitter(170) - [130, 0], b0 + jitter(45)]
        t = np.linspace(0, 1, 80)[:, None]
        line = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]
        pts = [np.int32(line * 8)]
        for w, k, plus in ((wide, 0.6, 0), (int(wide * 0.65), 1, 0), (max(1, wide // 5), 1.05, 45)):     # ขอบมืด กลางสว่าง
            cv2.polylines(image, pts, False, tuple(min(255, c * k + plus) for c in color) + (255,), w, cv2.LINE_AA, 3)
        for end, before in ((line[0], line[6]), (line[-1], line[-7])):
            go = (end - before) / (np.linalg.norm(end - before) + 1e-6)
            far = end + go * wide * 4
            if rng.random() < 0.7:
                cv2.line(image, np.int32(far).tolist(), np.int32(far + go * wide * 2.2).tolist(), (190, 200, 205, 255), max(2, wide // 4), cv2.LINE_AA)
            side = np.array([-go[1], go[0]]) * wide * 0.8
            dark = rng.uniform(20, 55)
            cv2.fillPoly(image, [np.int32([end + side, far + side, far - side, end - side])], (dark, dark, dark, 255), cv2.LINE_AA)
            cv2.line(image, np.int32(end + side * 0.4).tolist(), np.int32(far + side * 0.4).tolist(), (dark + 30,) * 3 + (255,), 2, cv2.LINE_AA)
    return image


if __name__ == "__main__":
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    for split, count in HOW_MANY.items():
        os.makedirs(f"{OUT}/{split}")
        for i in range(count):
            rng = random.Random(f"{split}{i}")
            image = np.clip(ribbon(rng) if rng.random() < 0.6 else loose(rng), 0, 255).astype(np.uint8)
            y, x = np.nonzero(image[..., 3] > 30)
            image = image[y.min():y.max() + 1, x.min():x.max() + 1]
            k = min(1, 640 / max(image.shape[:2]))
            cv2.imwrite(f"{OUT}/{split}/{NUMBER}_{i}.png", cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        print(split, count, "รูป")
