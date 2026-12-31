"""
ตัดมือคนจริงออกจากรูป ไว้ทำฉาก "ยื่นมือถือของเข้ามาใกล้กล้อง" (5_Make_Scenes.py)

วิธีใช้: python 4_Cut_Hands.py
ข้อมูล: HaGRID ชุดย่อ 384p (CC BY-SA 4.0) https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p
คนเดียวกันอยู่ชุดเดียวกันเสมอ
"""
import glob
import hashlib
import json
import os
import random
from collections import Counter

import cv2
import numpy as np
from ultralytics import SAM

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RAW = "D:/deep pro/Datasets/raw_hands"
OUT = "D:/deep pro/Datasets/hands"
SAM_FILE = "D:/deep pro/Datasets/zip_sam/mobile_sam.pt"
POSES = ["ok", "fist", "palm", "stop", "stop_inverted"]     # จีบนิ้ว กำมือ แบมือ
WANT = {"train": 110, "val": 20, "test": 20}                # ท่าละกี่มือ
MIN_HAND = 70           # มือสูงน้อยกว่านี้ (พิกเซล) ไม่เอา

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def which_part(user):
    """แบ่งชุดตามคน: 75 / 12 / 13"""
    n = int(hashlib.md5(user.encode()).hexdigest(), 16) % 100
    return "train" if n < 75 else "val" if n < 87 else "test"


if __name__ == "__main__":
    notes = {}
    for f in glob.glob(f"{RAW}/ann/*.json"):
        notes.update(json.load(open(f)))
    people = {p: [] for p in WANT}      # รูปเต็มไว้เป็นฉากหลัง
    sam, count = SAM(SAM_FILE), Counter()
    for pose in POSES:
        files = sorted(os.listdir(f"{RAW}/{pose}"))
        random.Random(0).shuffle(files)
        for file in files:
            note = notes.get(file.rsplit(".", 1)[0])
            if not note or pose not in note["labels"]:
                continue
            part = which_part(note["user_id"])
            if len(people[part]) < WANT[part] * 12:
                people[part].append([f"{pose}/{file}", note["bboxes"]])
            if count[part, pose] >= WANT[part]:
                continue
            image = cv2.imread(f"{RAW}/{pose}/{file}")
            H, W = image.shape[:2]
            x, y, w, h = note["bboxes"][note["labels"].index(pose)]
            x1, y1, x2, y2 = x * W, y * H, (x + w) * W, min(H, (y + h * 1.25) * H)     # เผื่อลงไปถึงข้อมือ
            if h * H < MIN_HAND:
                continue
            mask = sam.predict(image, bboxes=[[x1, y1, x2, y2]], verbose=False)[0].masks.data[0].cpu().numpy()
            ys, xs = np.nonzero(mask)
            if len(xs) == 0 or np.ptp(ys) < 0.8 * h * H or np.ptp(xs) < 0.7 * w * W or np.ptp(xs) > 1.4 * w * W or np.ptp(ys) > 1.6 * h * H:
                continue
            a, b, c, d = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            alpha = cv2.GaussianBlur(mask[a:b, c:d].astype(np.uint8) * 255, (3, 3), 0)
            os.makedirs(f"{OUT}/{part}", exist_ok=True)
            cv2.imwrite(f"{OUT}/{part}/{pose}_{count[part, pose]:03d}.png", np.dstack([image[a:b, c:d], alpha]))
            count[part, pose] += 1
            if all(count[p, pose] >= WANT[p] for p in WANT):
                break
    json.dump(people, open(f"{OUT}/people.json", "w"))
    print(dict(count), {p: len(v) for p, v in people.items()})
