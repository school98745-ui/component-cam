"""
แยกเฟรมจากวิดีโอที่ถ่ายเอง เก็บเฉพาะภาพที่ชัดและไม่ซ้ำกัน
วิดีโอ 1 ไฟล์ = ของ 1 ชิ้น (หรือ 1 ฉาก) ภาพจากไฟล์เดียวกันต้องอยู่ชุดเดียวกันเสมอ ห้ามแบ่งไปทั้งสอนและสอบ

วิธีใช้: python 17_Video_To_Images.py ชนิด ไฟล์วิดีโอ
เช่น    python 17_Video_To_Images.py Capacitor-10mf D:/video/c1.mp4
        python 17_Video_To_Images.py many D:/video/table1.mp4      (หลายอย่างในฉากเดียว)
ภาพอยู่ในเครื่องนี้เท่านั้น ยังไม่มีกรอบเฉลย ต้องตีกรอบก่อนเอาไปสอน
"""
import hashlib
import os
import re
import sys

import cv2
import numpy as np

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

OUT = "D:/deep pro/Datasets/own_photos"
EVERY = 0.25            # ดูทุกกี่วินาที แล้วเลือกภาพที่ชัดสุดในช่วงนั้น
MOST = 60               # วิดีโอ 1 ไฟล์ เก็บไม่เกินกี่ภาพ
CHANGE = 4.0            # ต่างจากภาพก่อนหน้าน้อยกว่านี้ (0-255) ถือว่าซ้ำ
BLUR = 0.5              # ชัดน้อยกว่ากี่เท่าของค่ากลางทั้งวิดีโอ ไม่เอา
BIGGEST = 1920          # ย่อด้านยาวเหลือเท่านี้

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def sharp(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def best_frames(file):
    """ภาพที่ชัดสุดของแต่ละช่วง คืน [(ชัดแค่ไหน, ภาพ)]"""
    video = cv2.VideoCapture(file)
    step, best, now, slot = max(1, round((video.get(cv2.CAP_PROP_FPS) or 30) * EVERY)), None, 0, []
    while True:
        ok, frame = video.read()
        if ok:
            k = min(1, BIGGEST / max(frame.shape[:2]))
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame
            score = sharp(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            best = (score, frame) if best is None or score > best[0] else best
            now += 1
        if best and (not ok or now % step == 0):
            slot.append((best[0], cv2.imencode(".jpg", best[1], [1, 94])[1]))      # เก็บแบบบีบ วิดีโอยาวจะได้ไม่กินแรม
            best = None
        if not ok:
            return slot


def choose(frames):
    """ตัดภาพเบลอและภาพซ้ำ แล้วกระจายให้ทั่ววิดีโอ"""
    if not frames:
        return []
    least, keep, last = np.median([s for s, _ in frames]) * BLUR, [], None
    for score, data in frames:
        small = cv2.resize(cv2.imdecode(data, 0), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        if score >= least and (last is None or np.abs(small - last).mean() >= CHANGE):
            keep.append(data)
            last = small
    return [keep[i] for i in np.linspace(0, len(keep) - 1, MOST).round().astype(int)] if len(keep) > MOST else keep


if __name__ == "__main__":
    if len(sys.argv) != 3 or not re.fullmatch(r"[A-Za-z0-9-]+", sys.argv[1]) or not os.path.isfile(sys.argv[2]):
        raise SystemExit(__doc__)
    kind, file = sys.argv[1:]
    with open(file, "rb") as f:         # ชื่อโฟลเดอร์มาจากเนื้อไฟล์ ไฟล์เดิมรันซ้ำจะไม่ได้ภาพซ้ำอีกชุด
        folder = f"{OUT}/{kind}/video_{hashlib.md5(f.read(20_000_000)).hexdigest()[:10]}"
    if os.path.exists(folder):
        raise SystemExit(f"วิดีโอนี้เคยแยกแล้วที่ {folder}")
    frames = best_frames(file)
    good = choose(frames)
    if not good:
        raise SystemExit("เปิดวิดีโอนี้ไม่ได้ หรือไม่มีภาพที่ใช้ได้")
    os.makedirs(folder)
    for i, data in enumerate(good, 1):
        data.tofile(f"{folder}/{i:03d}.jpg")
    print(f"ดู {len(frames)} ช่วง เก็บ {len(good)} ภาพ ที่ {folder}")
