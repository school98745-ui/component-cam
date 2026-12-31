"""
เตรียมรูปสำหรับเทรน: ตรวจป้ายกำกับ แล้วแบ่งเป็น train / val / test

วิธีใช้: python -I 1_Split_Images.py
ข้อมูล: ElectroCom61 (CC BY 4.0) https://data.mendeley.com/datasets/6scy6h8sjz/2

รูปที่ถ่ายต่อกันของฉากเดียวกันต้องอยู่ชุดเดียวกัน
ถ้าแยกกัน โมเดลจะได้สอบกับรูปที่แทบเหมือนตอนเรียน คะแนนจะสูงเกินจริง
"""
import json
import os
import random
import re
import shutil
from collections import Counter
from datetime import datetime

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RAW = "D:/deep pro/Datasets/raw_ec61/ElectroCom-61_v2"
OUT = "D:/deep pro/Datasets/components"
SHARE = {"train": 0.75, "val": 0.15, "test": 0.10}
SAME_SCENE_SECONDS = 15     # ถ่ายห่างกันไม่เกินนี้ ถือว่าฉากเดียวกัน
SEED = 0

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def read_labels(path):
    """อ่านป้ายกำกับ คืน (บรรทัดที่ดี, จำนวนบรรทัดเสีย) กรอบที่เลยขอบภาพจะถูกตัดให้พอดี"""
    good, bad = [], 0
    for line in open(path):
        try:
            c, x, y, w, h = line.split()
            c, x, y, w, h = int(c), float(x), float(y), float(w), float(h)
        except ValueError:
            bad += 1
            continue
        x1, y1, x2, y2 = max(0, x - w / 2), max(0, y - h / 2), min(1, x + w / 2), min(1, y + h / 2)
        if not 0 <= c < len(NAMES) or x2 - x1 < 0.002 or y2 - y1 < 0.002:
            bad += 1
            continue
        good.append((c, f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"))
    return good, bad


def same_scene(a, b):
    """สองรูปที่เรียงติดกัน ถ่ายฉากเดียวกันไหม"""
    if a["phone"] != b["phone"]:
        return False
    if a["time"]:
        return b["time"] - a["time"] <= SAME_SCENE_SECONDS
    # มือถือเครื่องที่ชื่อไฟล์ไม่มีเวลา ดูจากเลขรูปติดกันและมีของเหมือนกัน
    return b["number"] - a["number"] <= 1 and set(a["classes"]) == set(b["classes"])


def load_photos():
    photos, bad = [], 0
    for folder in ("train", "valid", "test"):
        for file in sorted(os.listdir(f"{RAW}/{folder}/images")):
            labels, wrong = read_labels(f"{RAW}/{folder}/labels/{file[:-4]}.txt")
            bad += wrong
            name = file.split(".rf.")[0]
            digits = re.sub(r"\D", "", name)
            has_time = len(digits) >= 14
            photos.append({
                "file": file, "path": f"{RAW}/{folder}/images/{file}",
                "phone": re.sub(r"\d", "", name),
                "time": datetime.strptime(digits[:14], "%Y%m%d%H%M%S").timestamp() if has_time else 0,
                "number": int(digits),
                "labels": [text for c, text in labels],
                "classes": Counter(c for c, text in labels),
            })
    photos.sort(key=lambda p: (p["phone"], p["time"], p["number"]))
    return photos, bad


def split(scenes, total):
    """แจกทีละฉาก ให้ชุดที่ยังขาดชนิดนั้นมากที่สุดก่อน ทุกชนิดจะได้มีครบทั้ง 3 ชุด"""
    count = {s: Counter() for s in SHARE}
    images = Counter()
    result = {s: [] for s in SHARE}
    all_images = sum(len(s) for s in scenes)
    random.Random(SEED).shuffle(scenes)
    scenes.sort(key=lambda s: min((total[c] for p in s for c in p["classes"]), default=10**9))
    for scene in scenes:
        have = sum((p["classes"] for p in scene), Counter())

        def need(s):
            by_class = [1 - count[s][c] / (total[c] * SHARE[s]) for c in have]
            return sum(by_class) / max(1, len(by_class)) + 0.5 * (1 - images[s] / (all_images * SHARE[s]))

        best = max(SHARE, key=need)
        result[best] += scene
        count[best] += have
        images[best] += len(scene)
    return result, count


if __name__ == "__main__":
    text = open(f"{RAW}/data.yaml", encoding="utf-8").read()
    NAMES = re.findall(r"'([^']+)'", re.search(r"names:\s*\[(.*?)\]", text, re.S).group(1))
    photos, bad = load_photos()

    scenes = []
    for i, photo in enumerate(photos):
        if i and same_scene(photos[i - 1], photo):
            scenes[-1].append(photo)
        else:
            scenes.append([photo])
    total = sum((p["classes"] for p in photos), Counter())
    print(f"{len(NAMES)} ชนิด {len(photos)} รูป {sum(total.values())} กรอบ ป้ายเสีย {bad}")
    print(f"รวมได้ {len(scenes)} ฉาก ฉากใหญ่สุด {max(map(len, scenes))} รูป")

    result, count = split(scenes, total)
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะแบ่งใหม่")
    for s, group in result.items():
        os.makedirs(f"{OUT}/{s}/images")
        os.makedirs(f"{OUT}/{s}/labels")
        for p in group:
            shutil.copyfile(p["path"], f"{OUT}/{s}/images/{p['file']}")
            with open(f"{OUT}/{s}/labels/{p['file'][:-4]}.txt", "w") as f:
                f.write("\n".join(p["labels"]) + "\n")
        print(f"{s:5} {len(group)} รูป {sum(count[s].values())} กรอบ ชนิดที่น้อยสุดมี {min(count[s][c] for c in range(len(NAMES)))}")
    # ไม่ใส่ path เพื่อให้ย้ายโฟลเดอร์ไปเครื่องไหนก็ได้
    with open(f"{OUT}/data.yaml", "w", encoding="utf-8") as f:
        f.write("train: train/images\nval: val/images\ntest: test/images\nnames: " + json.dumps(NAMES) + "\n")
