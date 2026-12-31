"""
ทำภาพระยะใกล้แบบใช้ปลายนิ้วหนีบของ เหมือนตอนยื่นของให้กล้องโน้ตบุ๊กจริงๆ
ต่างจากข้อ 5 ตรงที่นิ้วบังขาหรือปลายของ ของเอียงจนเห็นแค่ด้านข้าง และภาพนุ่มไม่คมเหมือนกล้องราคาถูก

วิธีใช้: python 9_Make_Pinch.py        ต้องทำข้อ 2, 3, 7 และ 8 ก่อน แล้วรัน 6_Make_Close.py join
นิ้วเป็นภาพที่วาดขึ้น ใช้สีผิวจากรูปมือจริงในข้อ 4  ป้ายครอบเฉพาะส่วนของของที่ยังเห็น
"""
import importlib
import math
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

scenes = importlib.import_module("5_Make_Scenes")

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ROOT = "D:/deep pro/Datasets"
OUT = ROOT + "/close_pinch"
HOW_MANY = {"train": 9000, "val": 300, "test": 600}
MAIN = {13, 38, 26, 39, 20, 50, 7, 31, 40, 30, 16, 37}      # C R ทรานซิสเตอร์ มอสเฟต IC ไดโอด LED
MAIN_SHARE = 0.65       # สัดส่วนภาพที่เป็นของหลัก ที่เหลือเป็นชนิดอื่น
EMPTY = 0.08            # มีแต่นิ้ว ไม่มีของ สอนให้ไม่เห็นนิ้วเป็นอุปกรณ์
SIZE = 320
MIN_VISIBLE = 0.3
WORKERS = 6
IC, WIRE = 30, 61
HAS_LEGS = {13, 38, 26, 39, 20, 50, 7, 31, 40, 16, 60, 37}      # ของที่ขาโผล่ออกมา บางภาพนิ้วบังขาจนไม่เห็นเลย
HAS_HOLE = {7, 31, 40}  # มีรูยึดน็อต มองทะลุเห็นข้างหลัง
NO_LEGS = 0.45

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def smooth(noise, size):
    """ลายนุ่มๆ ค่า -1 ถึง 1"""
    return cv2.resize(noise.uniform(-1, 1, (size, size)).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def skin(file):
    """สีผิวกลางมือจากรูปมือจริง"""
    hand = cv2.imread(file, cv2.IMREAD_UNCHANGED)
    inside = cv2.erode((hand[..., 3] > 200).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    pixels = hand[..., :3][inside if inside.sum() > 50 else hand[..., 3] > 127]
    return np.median(pixels, 0).astype(np.float32)


def finger(tip, angle, width, color, rng, noise):
    """นิ้ว 1 นิ้ว ปลายอยู่ที่ tip ยื่นไปทาง angle คืน (สี, ความทึบ)"""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    dx, dy = xx - tip[0], yy - tip[1]
    along, side = dx * math.cos(angle) + dy * math.sin(angle), -dx * math.sin(angle) + dy * math.cos(angle)
    side = side - rng.uniform(-0.0012, 0.0012) * along ** 2                     # งอเล็กน้อย
    half = width / 2 * (1 + 0.10 * np.tanh((along - width) / width) + 0.04 * smooth(noise, 5))
    round_part = np.minimum(along - half * 1.1, 0) / 1.1                        # ปลายมน
    far = np.sqrt(side ** 2 + round_part ** 2) / half
    alpha = np.clip((1 - far) * half / 2.0, 0, 1)
    light = rng.uniform(0, 2 * math.pi)
    slope = (side * math.cos(light) + round_part * math.sin(light)) / half
    shade = 1 - rng.uniform(0.15, 0.45) * np.clip(far, 0, 1) ** 3 + rng.uniform(0.05, 0.25) * slope + 0.05 * smooth(noise, 9) + 0.03 * smooth(noise, 40)
    for _ in range(rng.randint(0, 2)):                                          # รอยข้อนิ้ว
        shade -= rng.uniform(0.05, 0.2) * np.exp(-((along - width * rng.uniform(1.0, 2.2) - 0.1 * side) / rng.uniform(1.5, 4)) ** 2)
    image = color * shade[..., None]
    image[..., 2] += 12 * np.clip(1 - along / width, 0, 1)                      # ปลายนิ้วแดงกว่า
    if rng.random() < 0.35:                                                     # เห็นเล็บ
        nail = ((along - width * 0.5) / (width * 0.42)) ** 2 + (side / (width * 0.33)) ** 2
        nail = np.clip((1 - nail) * 5, 0, 1)[..., None]
        image = image * (1 - nail) + (image * 0.5 + np.float32([190, 195, 215]) * 0.5 * shade[..., None]) * nail
    return np.clip(image, 0, 255), alpha


def side_of_chip(rng):
    """IC มองจากด้านข้าง: แท่งดำ มีขอบบนสว่างกว่านิดหน่อย กับแถวขาเล็กๆ (บางทีมองไม่เห็นขา)"""
    pins = rng.choice([4, 4, 7, 7, 8, 8, 10, 14])
    w, body = pins * 22 + 14, rng.randint(26, 60)
    part = np.zeros((body + 30, w, 4), np.uint8)
    dark = rng.randint(18, 60)
    top = int(body * rng.uniform(0.15, 0.6))
    cv2.rectangle(part, (0, 0), (w - 1, body), (dark, dark, dark, 255), -1)
    cv2.rectangle(part, (0, 0), (w - 1, top), (dark + rng.randint(5, 30),) * 3 + (255,), -1)
    length, metal = rng.randint(4, 28), rng.randint(120, 230)
    for i in range(pins):
        x = 14 + i * 22
        cv2.rectangle(part, (x, body), (x + 7, body + length), (metal, metal, metal, rng.choice([255, 160])), -1)
    return part


def open_hole(part):
    """รูปจากเว็บตัดมาทั้งรูที่เป็นสีขาว เจาะให้มองทะลุ"""
    white = ((part[..., :3].min(2) > 232) & (part[..., 3] > 127)).astype(np.uint8)
    count, groups, info, _ = cv2.connectedComponentsWithStats(white)
    for g in range(1, count):
        x, y, w, h, area = info[g]
        if area > 0.003 * white.size and 0.4 < w / h < 2.5 and area > 0.55 * w * h:
            part[..., 3][cv2.dilate((groups == g).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    return part


def body_only(part):
    """หาว่าส่วนไหนเป็นตัว (หนา) ส่วนไหนเป็นขา (ผอม) คืนแผ่น 0/1 ของตัว"""
    solid = cv2.morphologyEx((part[..., 3] > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    thick = 2 * cv2.distanceTransform(cv2.copyMakeBorder(solid, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5).max()
    size = max(3, int(thick * 0.45)) | 1
    body = cv2.morphologyEx(solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return body if body.sum() > 0.08 * solid.sum() else solid


def cut_legs(part):
    """ตัดขาออก เหลือแต่ตัว"""
    body = body_only(part)
    ys, xs = np.nonzero(body)
    part = part.copy()
    part[..., 3] = part[..., 3] * body
    return part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def tilt(part, long_side, rng, squash):
    """บีบด้านใดด้านหนึ่งเหมือนมองเฉียง แล้วหมุน คืน (สี, ความทึบ, แผ่นเฉพาะตัว, ทิศจากตัวไปขา, ยาว, กว้าง)"""
    h, w = part.shape[:2]
    if w > h:           # ให้แกนยาวตั้งก่อน
        part = cv2.rotate(part, cv2.ROTATE_90_CLOCKWISE)
        h, w = w, h
    thin = part[..., 3] > 127
    legs = 1 if thin[h // 2:].sum() < thin[:h // 2].sum() else -1
    body = body_only(part)
    fw, fh = (squash, 1) if rng.random() < 0.6 else (1, squash)
    k = long_side / max(h, 1)
    size = max(8, int(w * k * fw)), max(8, int(h * k * fh))
    part, body = cv2.resize(part, size, interpolation=cv2.INTER_AREA), cv2.resize(body.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    h, w = part.shape[:2]
    d = int(math.hypot(h, w)) + 6
    angle = rng.uniform(0, 2 * math.pi)
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    turn = np.float32([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    moved = ((corners - [w / 2, h / 2]) * [[rng.uniform(0.85, 1), rng.uniform(0.9, 1)] for _ in range(4)]) @ turn + d / 2
    move = cv2.getPerspectiveTransform(corners, np.float32(moved))
    part, body = cv2.warpPerspective(part, move, (d, d), flags=cv2.INTER_LINEAR), cv2.warpPerspective(body, move, (d, d), flags=cv2.INTER_LINEAR)
    color = part[..., :3].astype(np.float32) * rng.uniform(0.6, 1.3) + rng.uniform(-10, 35)
    axis = np.array([0.0, 1.0]) @ turn
    return np.clip(color, 0, 255), part[..., 3].astype(np.float32) / 255, body, axis * legs, h, w


def soft_camera(image, rng, noise):
    """ภาพนุ่ม ลดจุดรบกวนจนลายหาย แสงจ้าหรือซีด แบบกล้องโน้ตบุ๊ก"""
    if rng.random() < 0.7:
        small = rng.randint(80, 230)
        image = cv2.resize(cv2.resize(image, (small, small), interpolation=cv2.INTER_AREA), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.6:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 3.0))
    if rng.random() < 0.2:
        n = rng.choice([5, 9, 13])
        line = np.zeros((n, n), np.float32)
        line[n // 2] = 1
        line = cv2.warpAffine(line, cv2.getRotationMatrix2D((n // 2, n // 2), rng.uniform(0, 180), 1), (n, n))
        image = cv2.filter2D(image, -1, line / line.sum())
    image = 255 * (np.clip(image, 0, 255) / 255) ** rng.uniform(0.55, 1.4)
    lift = rng.uniform(0, 45)                                                   # สีดำไม่ดำสนิท
    image = lift + image * (255 - lift) / 255 * rng.uniform(0.85, 1.15)
    grey = image.mean(2, keepdims=True)
    image = grey + (image - grey) * rng.uniform(0.6, 1.15)
    image += cv2.GaussianBlur(noise.normal(0, rng.uniform(1, 12), image.shape).astype(np.float32), (0, 0), rng.uniform(0.3, 1.2))
    return np.clip(image, 0, 255).astype(np.uint8)


def make(job):
    split, number, bg_file, file, hand_files = job
    rng, noise = random.Random(f"{split}{number}"), np.random.default_rng(number)
    bg = cv2.imread(bg_file)
    side = int(min(bg.shape[:2]) * rng.uniform(0.25, 0.95))
    x, y = rng.randint(0, bg.shape[1] - side), rng.randint(0, bg.shape[0] - side)
    image = cv2.resize(bg[y:y + side, x:x + side], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    if rng.random() < 0.25:                                                     # ผนังขาวสว่าง
        image = image * rng.uniform(0.05, 0.4) + rng.uniform(170, 235)
    if rng.random() < 0.6:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.8, 5))
    hand_file = rng.choice(hand_files)
    color = skin(hand_file) * rng.uniform(0.8, 1.25)

    long_side = SIZE * rng.uniform(0.2, 0.85)
    center = np.array([rng.uniform(0.32, 0.68), rng.uniform(0.28, 0.65)]) * SIZE
    number_class = int(os.path.basename(file)[:2]) if file else None
    if number_class == WIRE:
        long_side = SIZE * rng.uniform(0.7, 1.9)
    if rng.random() < 0.6:                                                      # มือจริงอยู่ด้านหลัง
        h_color, h_alpha, hold, *_ = scenes.get_hand(hand_file, SIZE * rng.uniform(1.0, 2.6), rng)
        where = center + [rng.uniform(-60, 60), rng.uniform(20, 120)] - np.array(hold)
        image, _ = scenes.put(image, h_color, h_alpha, int(where[0]), int(where[1]), [])

    lines, axis, length, full, area = [], np.array([math.cos(number), math.sin(number)]), long_side, None, 1
    if file:
        part = side_of_chip(rng) if number_class == IC and rng.random() < 0.3 else cv2.imread(file, cv2.IMREAD_UNCHANGED)
        if number_class in HAS_HOLE:
            part = open_hole(part)
        bare = number_class in HAS_LEGS and rng.random() < NO_LEGS
        if bare:
            part = cut_legs(part)
            long_side = min(long_side, SIZE * 0.7)
        squash = rng.uniform(0.3, 1) if rng.random() < 0.5 and number_class != WIRE else 1
        p_color, p_alpha, p_body, axis, length, width = tilt(part, long_side, rng, squash)
        d = p_alpha.shape[0]
        placed = []
        if number_class != WIRE and rng.random() < 0.6:                         # นิ้วที่อยู่หลังของ
            back = center + axis * length * rng.uniform(0.0, 0.4)
            f_color, f_alpha = finger(back, math.atan2(axis[1], axis[0]) + rng.uniform(-0.9, 0.9), rng.uniform(55, 130), color * rng.uniform(0.75, 1), rng, noise)
            image = scenes.blend(image, f_color, f_alpha)
        image, full = scenes.put(image, p_color, p_alpha, int(center[0] - d / 2), int(center[1] - d / 2), placed)
        area = float(p_alpha.sum())
        _, body = scenes.put(image, p_color, p_body, int(center[0] - d / 2), int(center[1] - d / 2), [])
        body_area = float(p_body.sum())

    # นิ้วหน้า 1-2 นิ้ว ทับฝั่งขาเป็นส่วนใหญ่ บางทีทับอีกปลายด้วย
    ends = [1 if rng.random() < 0.75 else -1]
    if rng.random() < 0.45:
        ends.append(-ends[0])
    if number_class == WIRE and rng.random() < 0.4:
        ends = []
    for end in ends:
        width = rng.uniform(50, 130) if long_side > 110 else rng.uniform(40, 95)
        tip = center + axis * end * length * rng.uniform(0.12, 0.5) + [rng.uniform(-10, 10), rng.uniform(-10, 10)]
        out = math.atan2(*(axis * end)[::-1]) + rng.uniform(-1.1, 1.1)
        f_color, f_alpha = finger(tip, out, width, color * rng.uniform(0.9, 1.1), rng, noise)
        if full is not None:
            shadow = cv2.GaussianBlur(f_alpha, (0, 0), rng.uniform(3, 8)) * rng.uniform(0, 0.4)
            image = image * (1 - shadow[..., None])
            full, body = full * (1 - f_alpha), body * (1 - f_alpha)
        image = scenes.blend(image, f_color, f_alpha)

    if file:
        groups, marks, info, _ = cv2.connectedComponentsWithStats((full > 0.5).astype(np.uint8))
        keep = [g for g in range(1, groups) if info[g, 4] > 0.12 * max(1, info[1:, 4].max())]
        if not keep or full.sum() < MIN_VISIBLE * area * (0.3 if number_class == WIRE else 1) or full.sum() < 250 or number_class != WIRE and body.sum() < (0.3 if bare else 0.45) * body_area:
            return 0
        ys, xs = np.nonzero(np.isin(marks, keep))
        x1, x2, y1, y2 = xs.min() / SIZE, (xs.max() + 1) / SIZE, ys.min() / SIZE, (ys.max() + 1) / SIZE
        lines.append(f"{number_class} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    cv2.imwrite(f"{OUT}/{split}_pinch/images/{number:05d}.jpg", soft_camera(image, rng, noise), [1, rng.randint(55, 92)])
    with open(f"{OUT}/{split}_pinch/labels/{number:05d}.txt", "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return 1


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    backgrounds = scenes.backgrounds()
    for split, count in HOW_MANY.items():
        os.makedirs(f"{OUT}/{split}_pinch/images")
        os.makedirs(f"{OUT}/{split}_pinch/labels")
        by_class = {}
        for folder in ("cutouts", "cutouts_main", "cutouts_wires"):
            for f in sorted(os.listdir(f"{ROOT}/{folder}/{split}")):
                by_class.setdefault(int(f[:2]), []).append(f"{ROOT}/{folder}/{split}/{f}")
        main, other = [c for c in by_class if c in MAIN], [c for c in by_class if c not in MAIN]
        hands = [f"{ROOT}/hands/{split}/{f}" for f in sorted(os.listdir(f"{ROOT}/hands/{split}"))]
        rng, jobs = random.Random(split), []
        for i in range(count):
            file = None if rng.random() < EMPTY else rng.choice(by_class[rng.choice(main if rng.random() < MAIN_SHARE else other + [WIRE] * 5)])
            jobs.append((split, i, backgrounds[split][i % len(backgrounds[split])], file, hands))
        with Pool(WORKERS) as pool:
            print(split, "ได้", sum(pool.imap_unordered(make, jobs, 20)), "ภาพ", flush=True)
