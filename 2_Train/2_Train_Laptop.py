"""
เทรนต่อแบบเบาบนโน้ตบุ๊กที่ไม่มีการ์ดจอ เริ่มจาก CircuitCoach ให้ชินกับฉากคนถือของ
ใช้ลองกับเว็บระหว่างรอตัวหลักจาก 1_Train.py เท่านั้น

วิธีใช้: python 2_Train_Laptop.py
ข้อควรรู้: CircuitCoach เคยเห็นรูปของ ElectroCom61 มาแล้ว คะแนนของตัวนี้จึงใช้เป็นผลสอบในรายงานไม่ได้
"""
from ultralytics import YOLO

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

START = "../4_App/models/circuitcoach.pt"
DATA = "D:/deep pro/Datasets/all.yaml"
RUNS = "D:/deep pro/runs"
EPOCHS = 4
FREEZE = 10     # ไม่แก้ชั้นแรกๆ ที่มองเส้นกับรูปทรงเป็นอยู่แล้ว จะได้เทรนเร็วขึ้น

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

if __name__ == "__main__":
    YOLO(START).train(data=DATA, epochs=EPOCHS, freeze=FREEZE, batch=8, imgsz=640, device="cpu", workers=0,
                      optimizer="AdamW", lr0=0.0005, warmup_epochs=0.3, close_mosaic=1, degrees=180, flipud=0.5,
                      seed=0, project=RUNS, name="laptop_n", exist_ok=True)
