"""
สอบโมเดลกับชุด test ที่ไม่เคยใช้เทรน แล้วลองทายรูปให้ดู (ตามแล็บ Week 9)

วิธีใช้: python 1_Test.py "ที่อยู่ของ best.pt"

ได้ในโฟลเดอร์ results:
    table/  ผลสอบรูปจริงบนโต๊ะ มี confusion matrix และกราฟ
    hand/   ผลสอบฉากคนถือของ (ภาพประกอบขึ้น ต้องรายงานแยก)
    predict/  รูปที่ลองทาย พร้อมกรอบและเปอร์เซ็นต์
    score.txt  คะแนนรวม และชนิดที่ทำได้แย่ที่สุด ไว้วิเคราะห์ว่าผิดเพราะอะไร
"""
import os
import random
import sys

from ultralytics import YOLO

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

TABLE = "D:/deep pro/Datasets/all.yaml"         # รูปจริงบนโต๊ะ
HAND = "D:/deep pro/Datasets/scenes.yaml"       # ฉากคนถือของ
IMAGES = "D:/deep pro/Datasets/components/test/images"
OUT = "results"
HOW_MANY = 12       # ลองทายกี่รูป
CONF = 0.40         # เปอร์เซ็นต์ต่ำกว่านี้ไม่แสดง
SEED = 0

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def test(model, data, name):
    """สอบ 1 ชุด คืนข้อความสรุปคะแนน"""
    r = model.val(data=data, split="test", project=os.path.abspath(OUT), name=name, exist_ok=True, plots=True, verbose=False, workers=0)
    lines = [f"[{name}] mAP50 {r.box.map50:.3f}  mAP50-95 {r.box.map:.3f}  precision {r.box.mp:.3f}  recall {r.box.mr:.3f}"]
    worst = sorted(zip(r.box.ap50, r.box.ap_class_index))[:10]
    lines += [f"    {model.names[int(c)]:32} mAP50 {score:.3f}" for score, c in worst]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('ใส่ที่อยู่โมเดลด้วย เช่น python 1_Test.py "D:/deep pro/runs/parts_m/weights/best.pt"')
    model = YOLO(sys.argv[1])
    text = f"โมเดล: {sys.argv[1]}\n\n" + test(model, TABLE, "table") + "\n\n" + test(model, HAND, "hand")
    with open(f"{OUT}/score.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)

    # ลองทายรูปจากชุด test แบบสุ่ม
    random.seed(SEED)
    files = random.sample(sorted(os.listdir(IMAGES)), HOW_MANY)
    model.predict([f"{IMAGES}/{f}" for f in files], conf=CONF, save=True, project=os.path.abspath(OUT), name="predict", exist_ok=True, verbose=False)
