"""
ตัวอ่านค่า R จากกล้อง: หาแถบสี เรียงลำดับ แล้วใช้ ohm.py คิดเป็นโอห์ม

ดู 2 รอบ รอบแรกหาว่า R เอียงกี่องศา รอบสองหมุนให้นอนและขยาย แล้วค่อยอ่านจริง
ภาพเว้นภาพจะแก้แสงและสีก่อนอ่าน ถ้าภาพเดิมกับภาพที่แก้แล้วได้ค่าไม่ตรงกัน แปลว่าแสงหลอก จะไม่บอกว่ามั่นใจ
เป็นค่าที่มีขายจริงถึงจะตอบ และต้องอ่านตรงกันหลายภาพถึงจะบอกว่ามั่นใจ ไม่งั้นบอกว่ายังอ่านไม่ได้
"""
import math
import os
from collections import Counter, deque

import cv2
import numpy as np
from ultralytics import YOLO

import ohm

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

BAND_FILE = "models/bands.pt"
SIZE = 320
CONF = 0.25             # แถบที่มั่นใจต่ำกว่านี้ ไม่นับ
WEAK = 0.02             # สีอื่นที่เป็นไปได้ของแถบเดียวกัน เก็บไว้เทียบถ้าคะแนนเกินนี้
WIDE = 1.3              # ครอปกว้างกว่ากรอบ R กี่เท่า
LOOK_BACK = 8           # ดูย้อนหลังกี่ภาพ
NEED = 4                # ต้องอ่านได้ค่าเดียวกันกี่ภาพ

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

model = YOLO(BAND_FILE) if os.path.exists(BAND_FILE) else None


def find(image, conf):
    """หาแถบสีในภาพ คืน [(สี, x, y, กว้าง, สูง, มั่นใจ)]"""
    result = model.predict(image, imgsz=SIZE, conf=conf, max_det=300, verbose=False)[0]
    return [(result.names[int(c)], *box, p) for box, c, p in zip(result.boxes.xywh.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())]


def cut(image, center, side, angle):
    """ตัดสี่เหลี่ยมรอบ R หมุนตามมุม แล้วขยายเป็นขนาดที่โมเดลใช้"""
    move = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, SIZE / side)
    move[:, 2] += SIZE / 2 - np.array(center)
    return cv2.warpAffine(image, move, (SIZE, SIZE), flags=cv2.INTER_AREA if side > SIZE else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), move


def one_row(found, conf):
    """รวมกรอบที่ซ้อนกันเป็นแถบเดียว เก็บคะแนนของทุกสี แล้วเรียงซ้ายไปขวา คืน [{สี: คะแนน}]"""
    strong = [f for f in found if f[5] >= conf]
    if not strong:
        return []
    middle, tall = np.median([f[2] for f in strong]), np.median([f[4] for f in strong])
    rows = []           # [x, กว้าง, {สี: คะแนน}]
    for f in sorted(found, key=lambda f: -f[5]):
        if abs(f[2] - middle) > 0.5 * tall:
            continue
        same = next((r for r in rows if abs(f[1] - r[0]) < 0.5 * min(f[3], r[1])), None)
        if same:
            same[2][f[0]] = max(f[5], same[2].get(f[0], 0))
        elif f[5] >= conf:
            rows.append([f[1], f[3], {f[0]: f[5]}])
    return [r[2] for r in sorted(rows, key=lambda r: r[0])]


def fix_light(image, box):
    """แก้แสงรอบตัว R คืน (ภาพที่ตัดมา, กรอบใหม่) ทำ 2 อย่าง
    1. ปรับให้ตรงกลางสว่างพอดี   2. แก้สีเพี้ยน โดยถือว่าสีรวมของภาพควรเป็นเทา (วิธี Shades of Gray)"""
    H, W = image.shape[:2]
    x, y = (box[0] + box[2]) / 2 * W, (box[1] + box[3]) / 2 * H
    half = max((box[2] - box[0]) * W, (box[3] - box[1]) * H) * 0.8
    left, top = int(max(0, x - half)), int(max(0, y - half))
    part = image[top:int(y + half) + 1, left:int(x + half) + 1]
    h, w = part.shape[:2]
    middle = np.median(cv2.cvtColor(part[h // 4:h * 3 // 4 + 1, w // 4:w * 3 // 4 + 1], cv2.COLOR_BGR2GRAY))
    power = np.clip(math.log(0.5) / math.log(np.clip(middle, 5, 250) / 255), 0.45, 1.6)
    part = 255 * (part / 255.0) ** power
    use = part[part.max(axis=2) < 250]          # ไม่นับจุดที่ขาวจ้า
    color = ((use if len(use) > 50 else part.reshape(-1, 3)) ** 6).mean(axis=0) ** (1 / 6)
    part = np.clip(part * color.mean() / np.maximum(color, 1), 0, 255).astype(np.uint8)
    return part, [(box[0] * W - left) / w, (box[1] * H - top) / h, (box[2] * W - left) / w, (box[3] * H - top) / h]


def read(image, box, conf=CONF):
    """box = กรอบของ R เป็นสัดส่วน 0-1 คืนแถบเรียงตามแนวตัว R แต่ละแถบคือ {สี: คะแนน}"""
    H, W = image.shape[:2]
    x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    side = max(x2 - x1, y2 - y1) * WIDE
    small, move = cut(image, ((x1 + x2) / 2, (y1 + y2) / 2), side, 0)
    found = find(small, conf * 0.6)
    if len(found) < 3:
        return []
    points = np.array([f[1:3] for f in found])
    middle = np.median(points, 0)
    _, _, axis = np.linalg.svd(points - points.mean(0))
    angle = math.degrees(math.atan2(axis[0][1], axis[0][0]))
    back = cv2.invertAffineTransform(move)
    middle = back[:, :2] @ middle + back[:, 2]
    long = np.ptp((points - points.mean(0)) @ axis[0]) * side / SIZE
    straight, _ = cut(image, middle, max(long * 1.9, 24), angle)
    return one_row(find(straight, WEAK), conf)


class Reader:
    """จำค่าที่อ่านได้ข้ามภาพ ใช้ 1 ตัวต่อกล้อง 1 ตัว"""

    def __init__(self):
        self.past = deque(maxlen=LOOK_BACK)     # (ค่าที่อ่านได้, แก้แสงไหม) หรือ None = ภาพนั้นไม่มี R
        self.fixed = False                      # ภาพล่าสุดแก้แสงไหม

    def look(self, image, box):
        """อ่าน 1 ภาพ สลับภาพเดิมกับภาพที่แก้แสงแล้ว"""
        self.fixed = not self.fixed
        return read(*fix_light(image, box)) if self.fixed else read(image, box)

    def update(self, colors):
        """รับแถบของภาพใหม่ (None = ภาพนี้ไม่มี R) คืน (ข้อความ, มั่นใจไหม)"""
        if colors is None:
            self.past.append(None)
            if not any(self.past):
                self.past.clear()
            return "", False
        self.past.append((tuple(ohm.from_camera(colors)), self.fixed))
        good = [p for p in self.past if p and p[0]]
        if not good:
            return "ยังอ่านแถบสีไม่ได้ หันให้เห็นครบทุกแถบ นิ้วไม่บัง", False
        ways, votes = Counter(p[0] for p in good).most_common(1)[0]
        both = len({fixed for w, fixed in good if w == ways}) == 2
        return tell(ways), votes >= NEED and both


def once(image, box):
    """อ่านจากรูปเดียว (รูปนิ่ง) คืนสีเรียงกัน เช่น "น้ำตาล ดำ แดง ทอง" เฉพาะตอนภาพเดิมกับภาพที่แก้แสงแล้วอ่านได้ค่าเดียวกัน ไม่อย่างนั้นคืนคำว่าง"""
    if model is None:
        return ""
    first, second = ohm.from_camera(read(image, box)), ohm.from_camera(read(*fix_light(image, box)))
    return ohm.thai(first[0][0]) if len(first) == len(second) == 1 and first[0][1] == second[0][1] else ""


def tell(ways):
    return " หรือ ".join(f"{ohm.show(o)} ±{p:g}% ({ohm.thai(c)})" for c, o, p in ways)
