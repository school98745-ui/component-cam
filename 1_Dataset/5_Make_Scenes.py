"""
สร้างฉากคนยื่นมือถืออุปกรณ์หน้ากล้อง จากของที่ตัดไว้ (2_Cut_Parts.py, 3_Cut_Chips.py, 4_Cut_Hands.py)
    ใกล้กล้อง  มือใหญ่ยื่นเข้ามาจากขอบจอ คนอยู่ข้างหลัง ของโดนนิ้วบังหรือหลุดขอบบางส่วน
    ไม่มีมือ    ของอยู่หน้าฉากทั่วไป
    ไม่มีของ    มีแต่คนหรือมือเปล่า สอนให้ไม่เดามั่ว

วิธีใช้: python 5_Make_Scenes.py          ทุกชนิด
       python 5_Make_Scenes.py wires    เฉพาะสายจัมเปอร์ (7_Draw_Wires.py)
       python 5_Make_Scenes.py main     เฉพาะ C R ทรานซิสเตอร์ IC (8_Cut_Web.py)
ฉากพวกนี้เป็นภาพประกอบขึ้น ไม่ใช่ภาพถ่ายจริง ตอนรายงานผลต้องแยกคะแนนกับรูปจริงเสมอ
รูปคนและมือ: HaGRID (CC BY-SA 4.0)  รูปห้องและของทั่วไป: COCO val2017
"""
import json
import math
import os
import random
import sys
from multiprocessing import Pool

import cv2
import numpy as np

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

CUTOUTS = "D:/deep pro/Datasets/cutouts"
HANDS = "D:/deep pro/Datasets/hands"
PEOPLE = "D:/deep pro/Datasets/raw_hands"
COCO = "D:/deep pro/Datasets/raw_coco"
OUT = "D:/deep pro/Datasets/scenes"
HOW_MANY = {"train": 4000, "val": 500, "test": 500}
SIZE = (640, 480)
HELD = 0.75             # สัดส่วนฉากที่มีมือถือของ
EMPTY = 0.12            # สัดส่วนฉากที่ไม่มีของเลย สอนให้ไม่เดามั่วเวลาเห็นแต่คน
MIN_VISIBLE = 0.45      # ของต้องโผล่ให้เห็นอย่างน้อยเท่านี้ ไม่งั้นไม่นับ
WORKERS = 5
BIGGER = 1              # ขยายของที่ไม่มีมือถือกี่เท่า

if "wires" in sys.argv[1:]:
    CUTOUTS, OUT = "D:/deep pro/Datasets/cutouts_wires", "D:/deep pro/Datasets/scenes_wires"
    HOW_MANY = {"train": 700, "val": 60, "test": 100}
    HELD, EMPTY, MIN_VISIBLE, BIGGER = 0.6, 0, 0.3, 2      # สายยาว ล้นจอได้
if "main" in sys.argv[1:]:
    CUTOUTS, OUT = "D:/deep pro/Datasets/cutouts_main", "D:/deep pro/Datasets/scenes_main"
    HOW_MANY = {"train": 2400, "val": 160, "test": 300}
    HELD, EMPTY = 0.85, 0

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def backgrounds():
    """ฉากหลัง: คนหน้ากล้องในบ้าน 3 ส่วน ห้องและของทั่วไป 1 ส่วน แบ่ง 3 ชุดไม่ให้ซ้ำกัน"""
    people = json.load(open(f"{HANDS}/people.json"))
    info = json.load(open(f"{COCO}/instances_val2017.json"))
    has_person = {a["image_id"] for a in info["annotations"] if a["category_id"] == 1}
    rooms = [i["file_name"] for i in info["images"] if i["id"] not in has_person]
    random.Random(0).shuffle(rooms)
    a, b = int(len(rooms) * 0.75), int(len(rooms) * 0.87)
    result = {}
    for name, group in (("train", rooms[:a]), ("val", rooms[a:b]), ("test", rooms[b:])):
        faces = [f"{PEOPLE}/{f}" for f, boxes in people[name]]
        random.Random(0).shuffle(faces)
        both = faces + [f"{COCO}/val2017/{f}" for f in group[:len(faces) // 3]]
        random.Random(1).shuffle(both)
        result[name] = both
    return result


def blend(image, color, alpha):
    return image * (1 - alpha[..., None]) + color * alpha[..., None]


def change_part(part, long_side, rng):
    """หมุน เอียง ย่อขยาย และเปลี่ยนแสงของชิ้นส่วน"""
    h, w = part.shape[:2]
    k = min(long_side / max(h, w), 3.5)
    p = cv2.resize(part, (max(8, int(w * k)), max(8, int(h * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    h, w = p.shape[:2]
    d = int(math.hypot(h, w) * 1.1) + 4
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    a = rng.uniform(0, 2 * math.pi)
    moved = (corners - [w / 2, h / 2]) @ np.float32([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    moved = moved * [[rng.uniform(0.82, 1.0), rng.uniform(0.82, 1.0)] for _ in range(4)] + d / 2
    p = cv2.warpPerspective(p, cv2.getPerspectiveTransform(corners, np.float32(moved)), (d, d), flags=cv2.INTER_LINEAR)
    color = p[..., :3].astype(np.float32) * rng.uniform(0.6, 1.35) + rng.uniform(-15, 25)
    color *= np.array([rng.uniform(0.9, 1.1) for _ in range(3)])
    return np.clip(color, 0, 255), p[..., 3].astype(np.float32) / 255


def put(image, color, alpha, x0, y0, placed):
    """วางรูปพื้นใสลงบนภาพ คืนภาพใหม่กับผืนความทึบเต็มจอ ของเดิมที่โดนทับจะถูกหักออก"""
    H, W = image.shape[:2]
    h, w = alpha.shape
    X1, Y1, X2, Y2 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    full = np.zeros((H, W), np.float32)
    if X2 <= X1 or Y2 <= Y1:
        return image, full
    a = alpha[Y1 - y0:Y2 - y0, X1 - x0:X2 - x0]
    full[Y1:Y2, X1:X2] = a
    image = image.copy()
    image[Y1:Y2, X1:X2] = blend(image[Y1:Y2, X1:X2], color[Y1 - y0:Y2 - y0, X1 - x0:X2 - x0], a)
    for old in placed:
        old[1] = old[1] * (1 - full)
    return image, full


def get_hand(file, height, rng):
    """มือ 1 ข้าง ขยายให้สูงตามที่บอก หมุนได้ คืน (สี, ความทึบ, จุดจับ, ข้อมือ, ทิศที่ของโผล่, แบมือไหม)"""
    hand = cv2.imread(file, cv2.IMREAD_UNCHANGED)
    if rng.random() < 0.5:
        hand = hand[:, ::-1].copy()
    k = height / hand.shape[0]
    hand = cv2.resize(hand, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    h, w = hand.shape[:2]
    # จุดจับ: จีบนิ้วกับกำมืออยู่ค่อนไปทางปลายนิ้ว แบมืออยู่กลางฝ่ามือ
    flat = "palm" in file or "stop" in file
    hold = (w * rng.uniform(0.35, 0.65), h * (rng.uniform(0.35, 0.6) if flat else rng.uniform(0.1, 0.4)))
    away = (0, -1)      # ทิศที่ของโผล่พ้นมือ
    # ท่าจีบนิ้วมีช่องวงกลมระหว่างนิ้วโป้งกับนิ้วชี้ ปลายนิ้วที่จับของอยู่ริมช่องนั้น
    shapes, tree = cv2.findContours((hand[..., 3] > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [c for c, t in zip(shapes, tree[0]) if t[3] >= 0 and cv2.contourArea(c) > 0.004 * h * w]
    if "ok" in file and holes:
        x, y, a, b = cv2.boundingRect(max(holes, key=cv2.contourArea))
        away = (1 if x + a / 2 > w / 2 else -1, -0.3)
        hold = (x + a / 2 + away[0] * a * 0.5, y + b / 2)
    # ปลายข้อมือจางหายไป ไม่ให้เห็นรอยตัด
    fade = np.clip((h - np.arange(h)) / (0.08 * h), 0, 1)[:, None]
    hand[..., 3] = (hand[..., 3] * fade).astype(np.uint8)
    d = int(math.hypot(h, w)) + 4
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-70, 70), 1)
    turn[:, 2] += [d / 2 - w / 2, d / 2 - h / 2]
    hand = cv2.warpAffine(hand, turn, (d, d))
    hold, wrist = turn @ [hold[0], hold[1], 1], turn @ [w / 2, h, 1]
    away = turn[:, :2] @ away
    color = np.clip(hand[..., :3].astype(np.float32) * rng.uniform(0.7, 1.2), 0, 255)
    return color, hand[..., 3].astype(np.float32) / 255, hold, wrist, away, flat


def make(job):
    part_name, number, bg_file, files, hands = job
    rng = random.Random(f"{part_name}{number}")
    noise = np.random.default_rng(number)
    W, H = SIZE
    bg = cv2.imread(bg_file)
    k = max(W / bg.shape[1], H / bg.shape[0]) * rng.uniform(1.0, 1.4)
    bg = cv2.resize(bg, (int(bg.shape[1] * k) + 1, int(bg.shape[0] * k) + 1))
    x, y = rng.randint(0, bg.shape[1] - W), rng.randint(0, bg.shape[0] - H)
    image = bg[y:y + H, x:x + W].astype(np.float32)
    if rng.random() < 0.5:
        image = image[:, ::-1].copy()
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.8, 2.5))   # ฉากหลังหลุดโฟกัส

    empty, held = rng.random() < EMPTY, rng.random() < HELD
    placed = []         # [ชนิด, ผืนความทึบที่ยังเห็น, พื้นที่เต็ม]
    for i in range(rng.choices([1, 2], [85, 15])[0] if held else rng.randint(1, 3)):
        cx, cy = rng.uniform(0.15, 0.85) * W, rng.uniform(0.2, 0.88) * H
        if held:
            size = H * rng.uniform(0.5, 1.7)                   # มือใหญ่เพราะอยู่ใกล้กล้อง
            h_color, h_alpha, hold, wrist, away, flat = get_hand(rng.choice(hands), size, rng)
            hx, hy = int(cx - hold[0]), int(cy - hold[1])
            # ข้อมือต้องอยู่นอกจอ ไม่งั้นจะเป็นมือลอย
            wx, wy = hx + wrist[0], hy + wrist[1]
            out = min((wx, -1, 0), (W - wx, 1, 0), (H - wy, 0, 1))
            if out[0] > 0:
                hx, hy = hx + int(out[1] * out[0]), hy + int(out[2] * out[0])
                cx, cy = cx + out[1] * out[0], cy + out[2] * out[0]
            long_side = min(size * rng.uniform(0.2, 0.7) * BIGGER, H * 0.85 * BIGGER)
        else:
            long_side = H * rng.uniform(0.12, 0.6) * BIGGER
        under = held and not flat                               # ของอยู่ใต้นิ้ว นิ้วบังบางส่วน
        if held and not under:
            image, _ = put(image, h_color, h_alpha, hx, hy, placed)
        if not empty:
            file = rng.choice(files)
            color, alpha = change_part(cv2.imread(f"{CUTOUTS}/{part_name}/{file}", cv2.IMREAD_UNCHANGED), long_side, rng)
            d = alpha.shape[0]
            if under:       # ดันของออกไปทางปลายนิ้ว ให้โผล่พ้นมือ
                cx, cy = np.array([cx, cy]) + away / (np.linalg.norm(away) + 1e-6) * long_side * rng.uniform(0.15, 0.55)
            image, full = put(image, color, alpha, int(cx - d / 2), int(cy - d / 2), placed)
            placed.append([int(file[:2]), full, float(alpha.sum())])
        if under:
            image, _ = put(image, h_color, h_alpha, hx, hy, placed)
        if held and flat and not empty and rng.random() < 0.7:  # นิ้วโป้งพับมาทับของบนฝ่ามือ
            side = rng.choice([-1, 1])
            keep = np.zeros_like(h_alpha)
            yy, xx = np.mgrid[0:keep.shape[0], 0:keep.shape[1]]
            keep[side * (xx - hold[0]) > long_side * rng.uniform(0.1, 0.35)] = 1
            image, _ = put(image, h_color, h_alpha * cv2.GaussianBlur(keep, (0, 0), 1.5), hx, hy, placed)

    # ให้ภาพเหมือนออกมาจากกล้องจริง
    image = 255 * (np.clip(image, 0, 255) / 255) ** rng.uniform(0.7, 1.5)
    if rng.random() < 0.45:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.8))
    if rng.random() < 0.2:
        n = rng.choice([5, 7, 9])
        line = np.zeros((n, n), np.float32)
        line[n // 2] = 1 / n
        line = cv2.warpAffine(line, cv2.getRotationMatrix2D((n // 2, n // 2), rng.uniform(0, 180), 1), (n, n))
        image = cv2.filter2D(image, -1, line / max(line.sum(), 1e-6))
    image = image + noise.normal(0, rng.uniform(1, 9), image.shape)

    lines = []
    for c, alpha, area in placed:
        ys, xs = np.nonzero(alpha > 0.5)
        if len(xs) < 40 or alpha.sum() < MIN_VISIBLE * area:
            continue
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    if placed and not lines:
        return 0        # ของโดนบังหมด ทิ้งฉากนี้
    name = f"scene_{number:05d}"
    cv2.imwrite(f"{OUT}/{part_name}/images/{name}.jpg", np.clip(image, 0, 255).astype(np.uint8), [1, rng.randint(55, 92)])
    with open(f"{OUT}/{part_name}/labels/{name}.txt", "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return 1


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    bgs = backgrounds()
    for name, count in HOW_MANY.items():
        os.makedirs(f"{OUT}/{name}/images")
        os.makedirs(f"{OUT}/{name}/labels")
        by_class = {}
        for f in sorted(os.listdir(f"{CUTOUTS}/{name}")):
            by_class.setdefault(f[:2], []).append(f)
        # ทุกชนิดมีโอกาสเท่ากัน ไม่ว่าจะตัดมาได้กี่ชิ้น
        most = max(map(len, by_class.values()))
        files = [f for group in by_class.values() for f in (group * most)[:most]]
        hands = [f"{HANDS}/{name}/{f}" for f in sorted(os.listdir(f"{HANDS}/{name}"))]
        jobs = [(name, i, bgs[name][i % len(bgs[name])], files, hands) for i in range(count)]
        with Pool(WORKERS) as pool:
            print(name, "ได้", sum(pool.imap_unordered(make, jobs, 20)), "ฉาก จากพื้นหลัง", len(bgs[name]), "รูป")
