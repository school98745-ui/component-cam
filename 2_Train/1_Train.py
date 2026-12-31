"""
เทรนโมเดลแยกชนิดอุปกรณ์ 61 ชนิด เริ่มจาก YOLO26 ที่เทรนมาแล้ว (transfer learning)

วิธีใช้: python 1_Train.py         เทรนตัวหลัก yolo26m
         python 1_Train.py n       เทรนตัวเล็ก yolo26n ไว้เทียบ (baseline)
         python 1_Train.py m ต่อ    เทรนต่อจากที่ค้างไว้

เสร็จแล้วได้ runs/parts_m/weights/best.pt พร้อมกราฟและ confusion matrix
แล้วสอบกับชุด test ที่โมเดลไม่เคยเห็นให้เลย 2 แบบ แยกคะแนนกัน: รูปจริงบนโต๊ะ และฉากคนถือของ
"""
import sys

import torch
from ultralytics import YOLO

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

DATA = "D:/deep pro/Datasets/all.yaml"               # เทรนด้วยรูปจริง + ฉากคนถือของ และสอบกับรูปจริง
DATA_HAND = "D:/deep pro/Datasets/scenes.yaml"       # สอบกับฉากคนถือของ (ภาพประกอบขึ้น)
EPOCHS = 100
PATIENCE = 20       # ไม่ดีขึ้นกี่รอบแล้วหยุดเอง
IMAGE_SIZE = 640
BATCH = -1          # -1 = ให้โปรแกรมเลือกให้พอดีกับการ์ดจอเอง
SEED = 0

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def train(start, name, **extra):
    """เทรน 1 โมเดล"""
    options = dict(data=DATA, epochs=EPOCHS, patience=PATIENCE, imgsz=IMAGE_SIZE, batch=BATCH, seed=SEED,
                   degrees=180, flipud=0.5,   # ของบนโต๊ะวางทิศไหนก็ได้
                   workers=4, project="runs", name=name, exist_ok=True)
    options.update(extra)
    model = YOLO(start)
    model.train(**options)
    return model


def test(model, data, title, **extra):
    """สอบกับชุด test ทำครั้งเดียวตอนจบ ห้ามเอาผลไปปรับแล้วสอบซ้ำ"""
    result = model.val(data=data, split="test", **extra)
    print(f"\nผลสอบ {title}: mAP50 {result.box.map50:.3f}  mAP50-95 {result.box.map:.3f}"
          f"  precision {result.box.mp:.3f}  recall {result.box.mr:.3f}")
    return result


if __name__ == "__main__":
    size = sys.argv[1] if len(sys.argv) > 1 else "m"
    name = f"parts_{size}"
    if not torch.cuda.is_available():
        raise SystemExit("เครื่องนี้ไม่เห็นการ์ดจอ NVIDIA ต้องลง torch แบบ CUDA ก่อน (ดูใน README)")
    print("การ์ดจอ:", torch.cuda.get_device_name(0))
    if len(sys.argv) > 2:
        YOLO(f"runs/{name}/weights/last.pt").train(resume=True)
    else:
        train(f"yolo26{size}.pt", name)
    best = YOLO(f"runs/{name}/weights/best.pt")
    test(best, DATA, "รูปจริงบนโต๊ะ", project="runs", name=f"{name}_test_table", exist_ok=True)
    test(best, DATA_HAND, "ฉากคนถือของ", project="runs", name=f"{name}_test_hand", exist_ok=True)
