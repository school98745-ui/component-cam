"""
ตัด C, R, ทรานซิสเตอร์ และ IC จากรูปฉากขาว เพิ่มให้ของหลักมีหน้าตาหลากหลายขึ้น

วิธีใช้: python 8_Cut_Web.py   แล้วสร้างฉากด้วย python 5_Make_Scenes.py main
ข้อมูล: Basic electronic components (ODbL) https://www.kaggle.com/datasets/julioazancort/basic-electronic-components
หลังตัดแล้วต้องดูรูปด้วยตา ย้ายรูปที่ผิดกอง (เช่น ตัวสามขาในกอง IC) ไปโฟลเดอร์ dropped ก่อนสร้างฉาก
แตกไฟล์ไว้ที่ RAW แยกโฟลเดอร์ตามชนิด รูปที่ลายและสีเกือบเหมือนกันใช้แค่รูปเดียว จึงไม่ข้ามชุด train / val / test
"""
import glob
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RAW = "D:/deep pro/Datasets/raw_basic"
OUT = "D:/deep pro/Datasets/cutouts_main"
CLASSES = {"Capacitor": 13, "Resistor": 50, "Transistor": 7, "IC": 30}
WANT = {"test": 50, "val": 40, "train": 450}
MIN_SIZE = 90           # ของยาวไม่ถึงกี่จุด ไม่เอา
WORKERS = 5

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def look(image):
    """ลายย่อของรูป ใช้หารูปที่เกือบเหมือนกัน"""
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1]), cv2.resize(image, (6, 6), interpolation=cv2.INTER_AREA).astype(np.int16)


def cut(image):
    """ตัดของออกจากฉากขาว ถ้าฉากไม่ขาว หรือมีหลายชิ้น คืน None"""
    h, w = image.shape[:2]
    edge = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]]).astype(int)
    if np.percentile(edge.min(1), 8) < 232:
        return None
    white = (image.min(2) > 236).astype(np.uint8)
    padded = cv2.copyMakeBorder(white, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    cv2.floodFill(padded, None, (0, 0), 2)              # ขาวที่ต่อกับขอบ = ฉาก ขาวข้างในตัว = ของ
    mask = (padded[1:-1, 1:-1] != 2).astype(np.uint8)
    count, groups, info, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return None
    big = 1 + int(info[1:, 4].argmax())
    x, y, a, b, area = info[big]
    if area < 0.8 * info[1:, 4].sum() or max(a, b) < MIN_SIZE or area < 0.03 * h * w or area > 0.8 * h * w:
        return None
    mask = cv2.erode((groups == big).astype(np.uint8) * 255, np.ones((2, 2), np.uint8))     # ตัดขอบขาวรอบตัวทิ้ง
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    return np.dstack([image, mask])[y:y + b, x:x + a]


def read_and_cut(file):
    image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
    return cut(image) if image is not None and max(image.shape[:2]) >= MIN_SIZE else None


if __name__ == "__main__":
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    for split in WANT:
        os.makedirs(f"{OUT}/{split}")
    for name, number in CLASSES.items():
        files = sorted(glob.glob(f"{RAW}/{name}/*"))
        random.Random(0).shuffle(files)
        shapes, colors, parts = [], [], []
        with Pool(WORKERS) as pool:
            cuts = [c for c in pool.imap(read_and_cut, files, 40) if c is not None]
        for part in cuts:
            if len(parts) == sum(WANT.values()):
                break
            shape, color = look(part[..., :3])
            if parts and ((np.unpackbits(np.array(shapes) ^ shape, axis=1).sum(1) < 7) & (np.abs(np.array(colors) - color).mean((1, 2, 3)) < 5)).any():
                continue            # ทั้งลายและสีคล้ายรูปที่มีแล้ว
            shapes.append(shape)
            colors.append(color)
            parts.append(part)
        for split, count in WANT.items():
            some, parts = parts[:count], parts[count:]
            for i, part in enumerate(some):
                k = min(1, 400 / max(part.shape[:2]))
                cv2.imwrite(f"{OUT}/{split}/{number:02d}_{i}.png", cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
            print(name, split, "จากที่ตัดได้", len(cuts), ":", len(some), "ชิ้น")
