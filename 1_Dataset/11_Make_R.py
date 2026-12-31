"""
ทำภาพ "ปลายนิ้วหนีบตัวต้านทาน" เพิ่มเข้าไปใน close62 เพราะลองกับกล้องจริงแล้ว R ยังหาไม่เจอเลย
ลาย R มาจากรูปถ่ายจริง (ดูที่มาใน 10_Make_Bands.py) ครึ่งหนึ่ง อีกครึ่งวาดขึ้น นิ้วบังปลายข้างหนึ่งเหมือนตอนถือจริง

วิธีใช้: python 11_Make_R.py   (ต้องรัน 6_Make_Close.py join ก่อน)
ทำแล้ว 2 ชุด
    SET = r    แถบสีชัด
    SET = r2   เพิ่มแบบแถบซีดจนเกือบกลืนกับตัว นิ้วใหญ่เต็มจอ และฉากหลังจ้า เพราะกล้องโน้ตบุ๊กให้ภาพแบบนั้น
"""
import importlib
import math
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

bands = importlib.import_module("10_Make_Bands")
pinch = bands.pinch

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

OUT = bands.ROOT + "/close62"
SET = "r2"
PALE = 0.65              # ทำแถบให้ซีดกี่ส่วนของภาพ (ชุด r ใช้ 0)
HOW_MANY = {"train": 3000, "val": 150, "test": 300}
REAL_SHARE = 0.55       # ใช้ลายจากรูปถ่ายจริงกี่ส่วน
WORKERS = 4
SIZE = 320
CLASS = 50              # Resistor

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def straight(split):
    """รูปถ่ายที่ R วางเกือบตรง ตัดเฉพาะตัวมาเป็นลายได้ [(ไฟล์, แนวตั้งไหม, กรอบแถบทั้งหมด)]"""
    good = []
    for name, marks in bands.load_real(split):
        p = np.array([np.reshape(v, (-1, 2)).mean(0) for _, v in marks])
        every = np.concatenate([np.reshape(v, (-1, 2)) for _, v in marks])
        wide, tall = np.ptp(p, 0)
        if len(p) >= 4 and min(wide, tall) < 0.12 * max(wide, tall):
            good.append((name, bool(tall > wide), (*every.min(0), *every.max(0))))
    return good


def real_part(item, rng):
    """ตัดตัว R จากรูปถ่าย คืน (ภาพ, ความทึบ) แนวนอน"""
    name, upright, (x1, y1, x2, y2) = item
    image = bands.read_real(name)
    H, W = image.shape[:2]
    x1, x2, y1, y2 = x1 * W, x2 * W, y1 * H, y2 * H
    more = 0.1 * max(x2 - x1, y2 - y1)
    if upright:
        y1, y2 = y1 - more, y2 + more
    else:
        x1, x2 = x1 - more, x2 + more
    part = image[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
    if upright:
        part = cv2.rotate(part, cv2.ROTATE_90_CLOCKWISE)
    part = cv2.resize(part, (400, max(90, int(400 * part.shape[0] / part.shape[1]))))
    h, w = part.shape[:2]
    u = np.minimum(np.arange(w), w - 1 - np.arange(w)) / w
    half = h / 2 * 0.95 * np.sqrt(np.clip(1 - np.clip(1 - u / 0.09, 0, 1) ** 2, 0, 1))
    alpha = np.clip((half - np.abs(np.arange(h)[:, None] - h / 2)) / 2, 0, 1)
    return part.astype(np.float32) * rng.uniform(0.8, 1.5), alpha


def make(job):
    split, number, bg_file, hand_file, item = job
    rng, noise = random.Random(f"{SET}{split}{number}"), np.random.default_rng(number + 2 * 10 ** 6)
    if item:
        part, alpha = real_part(item, rng)
    else:
        part, alpha, _, _ = bands.draw(rng, noise)
        part = part * rng.uniform(0.5, 1.1)
    if rng.random() < PALE:
        body = np.median(part[alpha > 0.5], axis=0)
        part = body + (part - body) * rng.uniform(0.2, 0.7)             # แถบซีดเข้าหาสีตัว
        part = part * rng.uniform(0.7, 1.1) + rng.uniform(0, 45)
    bg = cv2.imread(bg_file)
    side = int(min(bg.shape[:2]) * rng.uniform(0.25, 1))
    x, y = rng.randint(0, bg.shape[1] - side), rng.randint(0, bg.shape[0] - side)
    image = cv2.GaussianBlur(cv2.resize(bg[y:y + side, x:x + side], (SIZE, SIZE)).astype(np.float32), (0, 0), rng.uniform(0.5, 4))
    if rng.random() < 0.45:                                             # ข้างหลังสว่างจ้าเหมือนย้อนแสง
        image = image * 0.25 + rng.uniform(160, 215)
    h, w = alpha.shape
    angle = rng.uniform(0, 2 * math.pi)
    axis, long = np.array([math.cos(angle), math.sin(angle)]), SIZE * rng.uniform(0.2, 0.62)
    across, k = np.array([-axis[1], axis[0]]), long / w
    squash = rng.uniform(0.6, 1) if rng.random() < 0.35 else 1
    center = np.array([rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)]) * SIZE
    a, b = axis * long * squash / 2, across * h * k / 2
    corners = np.float32([center - a - b, center + a - b, center + a + b, center - a + b])
    # นิ้วจับปลายด้าน +axis ปลายอีกด้านอาจเห็นขาหรือไม่เห็น
    legs = [s for s in (-1, 1) if rng.random() < 0.45]
    for s in legs:
        far = center + axis * s * (long * squash / 2 + SIZE * rng.uniform(0.03, 0.4))
        metal = rng.uniform(90, 220)
        cv2.line(image, tuple(map(int, center + a * s * 0.9)), tuple(map(int, far)), (metal,) * 3, max(1, int(h * k * rng.uniform(0.08, 0.18))), cv2.LINE_AA)
    move = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
    alpha = cv2.warpPerspective(alpha.astype(np.float32), move, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    # ย่อก่อนค่อยวาง ภาพจะได้ไม่แตกเป็นเม็ด
    part = cv2.GaussianBlur(part, (0, 0), max(0.1, 0.4 / k))
    image = pinch.scenes.blend(image, cv2.warpPerspective(part, move, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), alpha)
    seen = alpha > 0.5
    full = seen.sum()
    skin = pinch.skin(hand_file) * rng.uniform(0.8, 1.25)
    if rng.random() < 0.92:
        spread, width = rng.uniform(0.15, 0.75), rng.uniform(55, 200)
        grip = center + a * rng.uniform(-0.1, 1.1)                      # บังตั้งแต่เกือบไม่บังถึงครึ่งตัว
        turn = rng.uniform(-0.8, 0.8)
        for s in ((-1, 1) if rng.random() < 0.85 else (1,)):
            tip = grip + across * s * rng.uniform(0, 0.25) * width
            color, cover = pinch.finger(tip, angle + turn + s * spread, width * rng.uniform(0.85, 1.15), skin, rng, noise)
            image = pinch.scenes.blend(image, color, cover)
            seen &= cover < 0.5
    ys, xs = np.nonzero(seen)
    if len(xs) < 0.3 * full or len(xs) < 120:
        return 0
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    image = image * [rng.uniform(0.88, 1.12) for _ in range(3)]
    cv2.imwrite(f"{OUT}/{split}_{SET}/images/{number:05d}.jpg", pinch.soft_camera(image, rng, noise), [1, rng.randint(60, 92)])
    with open(f"{OUT}/{split}_{SET}/labels/{number:05d}.txt", "w") as f:
        f.write(f"{CLASS} {(x1 + x2) / 2 / SIZE:.6f} {(y1 + y2) / 2 / SIZE:.6f} {(x2 - x1) / SIZE:.6f} {(y2 - y1) / SIZE:.6f}\n")
    return 1


if __name__ == "__main__":
    cv2.setNumThreads(1)
    backgrounds = pinch.scenes.backgrounds()
    for split, count in HOW_MANY.items():
        if os.path.exists(f"{OUT}/{split}_{SET}"):
            raise SystemExit(f"มี {split}_{SET} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
        os.makedirs(f"{OUT}/{split}_{SET}/images")
        os.makedirs(f"{OUT}/{split}_{SET}/labels")
        hands = sorted(bands.glob.glob(f"{bands.ROOT}/hands/{split}/*"))
        photos = straight(split)
        rng = random.Random(split)
        jobs = [(split, i, rng.choice(backgrounds[split]), rng.choice(hands), rng.choice(photos) if rng.random() < REAL_SHARE else None) for i in range(count)]
        with Pool(WORKERS) as pool:
            print(split, "ได้", sum(pool.imap_unordered(make, jobs, 20)), "ภาพ จากรูปถ่าย R", len(photos), "รูป", flush=True)
    with open(OUT + ("_r" if SET == "r2" else "") + ".yaml", encoding="utf-8") as f:
        text = f.read()
    text = text.replace("train: [", f"train: [train_{SET}/images, ").replace("val: [", f"val: [val_{SET}/images, ")
    with open(f"{OUT}_{SET}.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
