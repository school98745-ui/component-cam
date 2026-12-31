"""
ทำภาพระยะใกล้ ให้เหมือนภาพในกรอบเล็งของหน้าเว็บ (ยื่นของทีละชิ้นให้กล้อง)
ครอปรอบอุปกรณ์จากรูปจริงบนโต๊ะ และจากฉากคนถือของ แล้วทำให้เบลอ มืด หรือมีจุดรบกวนเหมือนกล้องโน้ตบุ๊ก

วิธีใช้: python 6_Make_Close.py          ต้องทำข้อ 1 และข้อ 5 ก่อน
       python 6_Make_Close.py wires    เพิ่มสายจัมเปอร์ ต้องทำข้อ 7 และ 5_Make_Scenes.py wires ก่อน
       python 6_Make_Close.py main     เพิ่ม C R ทรานซิสเตอร์ IC ต้องทำข้อ 8 และ 5_Make_Scenes.py main ก่อน
       python 6_Make_Close.py join     หลังทำข้อ 9 รวมทุกชุดเป็นชุดสอนเดียว close62.yaml
ชุด train / val / test แยกตามรูปต้นทาง จึงไม่มีรูปเดียวกันข้ามชุด
"""
import os
import random
import sys
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ROOT = "D:/deep pro/Datasets"
FROM = {"table": "components", "hand": "scenes"}        # รูปจริงบนโต๊ะ กับฉากคนถือของ
OUT = ROOT + "/close"
HOW_MANY = {"train": 4500, "val": 300, "test": 600}     # ต่อ 1 แหล่ง
EMPTY = 0.12            # สัดส่วนภาพที่ไม่มีของ สอนให้ไม่เดามั่ว
SIZE = 320
FILL = (0.18, 0.85)     # ของยาวเป็นกี่ส่วนของภาพ
MIN_VISIBLE = 0.6       # ของที่โดนขอบตัดเหลือน้อยกว่านี้ ไม่ใส่ป้าย
WORKERS = 5
# เลขชนิดที่รวมกัน: คาปาซิเตอร์มีขั้ว 2 ขนาด, เซรามิก 3 แบบ, มอสเฟตกับ IGBT รวมกับทรานซิสเตอร์ (ถามเบอร์จากคนแทน)
JOIN = {14: 13, 26: 38, 39: 38, 31: 7, 40: 7}

MODE = (sys.argv + [""])[1]
if MODE == "main":
    FROM, OUT, HOW_MANY, EMPTY = {"main": "scenes_main"}, ROOT + "/close_main", {"train": 3200, "val": 160, "test": 400}, 0
if MODE == "wires":
    FROM, OUT, HOW_MANY = {"wires": "scenes_wires"}, ROOT + "/close_wires", {"train": 900, "val": 60, "test": 100}
    EMPTY, FILL, MIN_VISIBLE = 0, (0.25, 1.8), 0.25      # สายยาว ล้นกรอบได้

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def read_labels(path):
    with open(path) as f:
        return [(int(c), *map(float, xywh)) for c, *xywh in (line.split() for line in f if line.strip())]


def like_webcam(image, rng, seed):
    """เบลอ มืดหรือสว่างไป และมีจุดรบกวน"""
    if rng.random() < 0.5:                                  # ของเล็กในกล้อง รายละเอียดหาย
        small = rng.randint(90, 240)
        image = cv2.resize(cv2.resize(image, (small, small), interpolation=cv2.INTER_AREA), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:                                  # หลุดโฟกัส
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.6, 3.0))
    if rng.random() < 0.3:                                  # มือสั่น
        n = rng.choice([5, 9, 13])
        line = np.zeros((n, n), np.float32)
        line[n // 2] = 1
        line = cv2.warpAffine(line, cv2.getRotationMatrix2D((n // 2, n // 2), rng.uniform(0, 180), 1), (n, n))
        image = cv2.filter2D(image, -1, line / line.sum())
    image = 255 * (image.astype(np.float32) / 255) ** rng.uniform(0.6, 1.6)
    image = (image - 128) * rng.uniform(0.6, 1.1) + 128 + rng.uniform(-15, 25)
    image += np.random.default_rng(seed).normal(0, rng.uniform(1, 9), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def make(job):
    split, name, folder, stem, target, seed = job
    rng = random.Random(seed)
    image = cv2.imread(f"{folder}/images/{stem}.jpg")
    H, W = image.shape[:2]
    boxes = [(c, x * W, y * H, w * W, h * H) for c, x, y, w, h in read_labels(f"{folder}/labels/{stem}.txt")]
    if target is None:
        side = rng.uniform(0.35, 0.8) * min(H, W)
        cx, cy = rng.uniform(side / 2, W - side / 2), rng.uniform(side / 2, H - side / 2)
    else:
        c, x, y, w, h = boxes[target]
        side = max(w, h) / rng.uniform(*FILL)
        room = max(0, (side - max(w, h)) / 2)
        cx, cy = x + rng.uniform(-room, room), y + rng.uniform(-room, room)
        side = min(side, H, W)
        cx, cy = min(max(cx, side / 2), W - side / 2), min(max(cy, side / 2), H - side / 2)
    x0, y0, side = int(cx - side / 2), int(cy - side / 2), int(side)
    x0, y0 = max(0, min(x0, W - side)), max(0, min(y0, H - side))
    lines = []
    for c, x, y, w, h in boxes:
        x1, y1, x2, y2 = max(x - w / 2, x0), max(y - h / 2, y0), min(x + w / 2, x0 + side), min(y + h / 2, y0 + side)
        if x2 <= x1 or y2 <= y1:
            continue
        if (x2 - x1) * (y2 - y1) < MIN_VISIBLE * w * h:
            if (x2 - x1) * (y2 - y1) > 0.15 * w * h and target is None:
                return 0        # ภาพที่ตั้งใจให้ไม่มีของ แต่มีของโผล่มาครึ่งๆ ทิ้งไป
            continue
        lines.append(f"{c} {((x1 + x2) / 2 - x0) / side:.6f} {((y1 + y2) / 2 - y0) / side:.6f} {(x2 - x1) / side:.6f} {(y2 - y1) / side:.6f}")
    if target is None and lines or target is not None and not lines:
        return 0
    crop = cv2.resize(image[y0:y0 + side, x0:x0 + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA if side > SIZE else cv2.INTER_CUBIC)
    cv2.imwrite(f"{OUT}/{split}_{name}/images/{seed:05d}.jpg", like_webcam(crop, rng, seed), [1, rng.randint(60, 92)])
    with open(f"{OUT}/{split}_{name}/labels/{seed:05d}.txt", "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return 1


def join():
    """รวมทุกชุด และรวมชนิดที่ดูจากหน้าตาแยกไม่ออกหรือไม่ต้องแยก ให้เป็นชนิดเดียว ป้ายเดิมไม่ถูกแก้ สร้างชุดใหม่แทน"""
    out = ROOT + "/close62"
    if os.path.exists(out):
        raise SystemExit(f"มี {out} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    for split in HOW_MANY:
        for name, folder in (("table", "close"), ("hand", "close"), ("wires", "close_wires"), ("main", "close_main"), ("pinch", "close_pinch")):
            source, target = f"{ROOT}/{folder}/{split}_{name}", f"{out}/{split}_{name}"
            os.makedirs(target + "/labels")
            os.makedirs(target + "/images")
            for file in os.listdir(source + "/labels"):
                with open(f"{source}/labels/{file}") as f:
                    rows = [line.split() for line in f if line.strip()]
                with open(f"{target}/labels/{file}", "w") as f:
                    f.writelines(" ".join([str(JOIN.get(int(r[0]), r[0]))] + r[1:]) + "\n" for r in rows)
                os.link(f"{source}/images/{file[:-4]}.jpg", f"{target}/images/{file[:-4]}.jpg")     # ใช้ไฟล์เดิม ไม่กินที่เพิ่ม
    with open(f"{ROOT}/scenes.yaml", encoding="utf-8") as f:
        names = f.read()
    names = names[names.index("names:"):].rstrip().rstrip("]") + ', "Jumper-Wire"]\n'
    # ไม่สอนด้วย hand (ของบนมือแบ) แล้ว เพราะภาพหนีบนิ้วใกล้ของจริงกว่า ใช้ hand แค่วัดผล
    every = lambda split, sets="table hand wires main pinch": "[" + ", ".join(f"{split}_{n}/images" for n in sets.split()) + "]"
    for file, test in (("close62", every("test")), ("close62_main", "test_main/images"), ("close62_table", "test_table/images"), ("close62_hand", "test_hand/images"), ("close62_pinch", "test_pinch/images")):
        with open(f"{ROOT}/{file}.yaml", "w", encoding="utf-8", newline="\n") as f:
            f.write(f"path: {out}\ntrain: {every('train', 'table wires main pinch')}\nval: {every('val')}\ntest: {test}\n{names}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if MODE == "join":
        join()
        raise SystemExit("รวมเสร็จแล้ว")
    if os.path.exists(OUT):
        raise SystemExit(f"มี {OUT} อยู่แล้ว ลบเองก่อนถ้าจะสร้างใหม่")
    for split, count in HOW_MANY.items():
        for name, source in FROM.items():
            folder = f"{ROOT}/{source}/{split}"
            os.makedirs(f"{OUT}/{split}_{name}/images")
            os.makedirs(f"{OUT}/{split}_{name}/labels")
            by_class, stems = defaultdict(list), []
            for file in sorted(os.listdir(f"{folder}/labels")):
                stem = file[:-4]
                stems.append(stem)
                for i, box in enumerate(read_labels(f"{folder}/labels/{file}")):
                    by_class[box[0]].append((stem, i))
            rng, jobs, classes = random.Random(split + name), [], sorted(by_class)
            for i in range(count):      # ทุกชนิดมีโอกาสเท่ากัน
                stem, target = (rng.choice(stems), None) if EMPTY and rng.random() < EMPTY else rng.choice(by_class[classes[i % len(classes)]])
                jobs.append((split, name, folder, stem, target, i))
            with Pool(WORKERS) as pool:
                print(split, name, "ได้", sum(pool.imap_unordered(make, jobs, 20)), "ภาพ", len(classes), "ชนิด")
    with open(f"{ROOT}/scenes.yaml", encoding="utf-8") as f:
        names = f.read()
    names = names[names.index("names:"):]
    if MODE:
        raise SystemExit("เสร็จแล้ว ครบทุกชุดแล้วรัน join ต่อ")
    train, val = "close/train_table close/train_hand", "close/val_table close/val_hand"
    files = {"close.yaml": "close/test_table close/test_hand", "close_table.yaml": "close/test_table", "close_hand.yaml": "close/test_hand"}
    paths = lambda text: "[" + ", ".join(p + "/images" for p in text.split()) + "]"
    for file, test in files.items():
        with open(f"{ROOT}/{file}", "w", encoding="utf-8", newline="\n") as f:
            f.write(f"path: {ROOT}\ntrain: {paths(train)}\nval: {paths(val)}\ntest: {paths(test)}\n{names}")
