"""
ตัดอุปกรณ์ออกจากพื้นหลัง เก็บเป็นรูปพื้นใส ไว้เอาไปวางในฉากคนถือของ (5_Make_Scenes.py)

วิธีใช้: python 2_Cut_Parts.py train
         python 2_Cut_Parts.py val
         python 2_Cut_Parts.py test
         python 2_Cut_Parts.py train เพิ่ม    เก็บชนิดที่ยังได้น้อย เช่น LED ที่ตัวใส โดยยอมให้ขอบขาดได้มากขึ้น
ใช้โมเดล MobileSAM ช่วยหาขอบของ โดยบอกกรอบที่มีอยู่แล้วให้มัน
"""
import os
import random
import sys
from collections import Counter

import cv2
import numpy as np
import torch
from ultralytics import SAM

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

DATA = "D:/deep pro/Datasets/components"
OUT = "D:/deep pro/Datasets/cutouts"
SAM_FILE = "D:/deep pro/Datasets/zip_sam/mobile_sam.pt"
PER_CLASS = {"train": 45, "val": 12, "test": 15}    # ต้องการชนิดละกี่ชิ้น
ENOUGH = 20             # รอบเก็บเพิ่ม ทำเฉพาะชนิดที่ได้น้อยกว่านี้
MIN_SIZE = 40           # ชิ้นที่ด้านยาวเล็กกว่านี้ (พิกเซล) ไม่เอา ภาพแตก
SEED = 0

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def read_boxes(path, w, h):
    boxes = []
    for line in open(path):
        c, x, y, a, b = map(float, line.split())
        boxes.append((int(c), [(x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h]))
    return boxes


def good_mask(mask, box, least):
    """ขอบที่ตัดได้ต้องเต็มกรอบเดิมพอสมควร ไม่งั้นแปลว่าตัดผิด"""
    ys, xs = np.nonzero(mask)
    if len(xs) < 80:
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    return np.ptp(xs) > least * w and np.ptp(ys) > least * h and np.ptp(xs) < 1.15 * w and np.ptp(ys) < 1.15 * h


if __name__ == "__main__":
    part = sys.argv[1]
    torch.set_num_threads(4)
    os.makedirs(f"{OUT}/{part}", exist_ok=True)
    sam, count = SAM(SAM_FILE), Counter()
    want, least, small = PER_CLASS[part], 0.75, MIN_SIZE
    if len(sys.argv) > 2:
        count.update(int(f[:2]) for f in os.listdir(f"{OUT}/{part}"))
        want, least, small = min(ENOUGH, want), 0.5, 28
    files = sorted(os.listdir(f"{DATA}/{part}/images"))
    random.Random(SEED).shuffle(files)

    for file in files:
        image = cv2.imread(f"{DATA}/{part}/images/{file}")
        h, w = image.shape[:2]
        boxes = [(c, b) for c, b in read_boxes(f"{DATA}/{part}/labels/{file[:-4]}.txt", w, h)
                 if count[c] < want and max(b[2] - b[0], b[3] - b[1]) >= small]
        if not boxes:
            continue
        masks = sam.predict(image, bboxes=[b for c, b in boxes], verbose=False)[0].masks.data.cpu().numpy()
        for (c, box), mask in zip(boxes, masks):
            if not good_mask(mask, box, least):
                continue
            ys, xs = np.nonzero(mask)
            y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            alpha = cv2.GaussianBlur(mask[y1:y2, x1:x2].astype(np.uint8) * 255, (3, 3), 0)
            cv2.imwrite(f"{OUT}/{part}/{c:02d}_{'b' if len(sys.argv) > 2 else ''}{count[c]:03d}.png", np.dstack([image[y1:y2, x1:x2], alpha]))
            count[c] += 1
    print(part, "ได้", sum(count.values()), "ชิ้น ชนิดที่น้อยสุด", min((count[c], c) for c in range(61)))
