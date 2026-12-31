"""
ตัด IC จากชุดรูปมือถือ 39 รุ่น มาเพิ่มในกองชิ้นส่วน (รันหลัง 2_Cut_Parts.py)

วิธีใช้: python 3_Cut_Chips.py
ข้อมูล: Look-alike electronic components (CC BY 4.0) https://zenodo.org/records/25617748
คนถ่ายคนเดียวกันอยู่ชุดเดียวกันเสมอ (ใช้ช่อง cross_device_fold ที่เจ้าของข้อมูลแบ่งไว้)
"""
import csv
import random
from collections import Counter

import cv2
import numpy as np
from ultralytics import SAM

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RAW = "D:/deep pro/Datasets/raw_lookalike"
OUT = "D:/deep pro/Datasets/cutouts"
SAM_FILE = "D:/deep pro/Datasets/zip_sam/mobile_sam.pt"
WANT = {"train": 90, "val": 20, "test": 25}
IC_CLASS = 30       # เลขชนิด IC-Chip

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def looks_like_chip(mask):
    """IC ต้องเป็นก้อนสี่เหลี่ยมผืนผ้าเต็มๆ อยู่ในภาพทั้งตัว"""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    H, W = mask.shape
    a, b = sorted(cv2.minAreaRect(c)[1])
    inside = x > 2 and y > 2 and x + w < W - 2 and y + h < H - 2
    return inside and a > 40 and 1.6 < b / a < 4 and cv2.contourArea(c) > 0.78 * a * b and mask.sum() < 0.5 * H * W


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(f"{RAW}/metadata.csv")) if r["label"].startswith("ic")]
    random.Random(0).shuffle(rows)
    sam, count = SAM(SAM_FILE), Counter()
    for r in rows:
        part = {"0": "test", "1": "val"}.get(r["cross_device_fold"], "train")
        if count[part] >= WANT[part]:
            continue
        image = cv2.imread(f"{RAW}/{r['file']}")
        h, w = image.shape[:2]
        result = sam.predict(image, points=[[w / 2, h / 2]], labels=[1], verbose=False)[0]
        if result.masks is None or not looks_like_chip(result.masks.data[0].cpu().numpy()):
            continue
        mask = result.masks.data[0].cpu().numpy()
        ys, xs = np.nonzero(mask)
        y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        alpha = cv2.GaussianBlur(mask[y1:y2, x1:x2].astype(np.uint8) * 255, (3, 3), 0)
        cv2.imwrite(f"{OUT}/{part}/{IC_CLASS}_chip{count[part]:03d}.png", np.dstack([image[y1:y2, x1:x2], alpha]))
        count[part] += 1
    print(dict(count))
