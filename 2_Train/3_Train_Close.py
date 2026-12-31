"""
สอนโมเดลสำหรับกรอบเล็งในหน้าเว็บ ดูของระยะใกล้ทีละชิ้น ใช้ภาพจาก 1_Dataset/6_Make_Close.py
ภาพเล็กกว่าตัวหลัก (320) จึงเทรนบนโน้ตบุ๊กที่ไม่มีการ์ดจอได้ และตอบเร็วกว่า

วิธีใช้: python 3_Train_Close.py
สอนมาแล้ว 8 รอบ
    รอบ 1  START = laptop_hand.pt       DATA = close.yaml    NAME = close_n   61 ชนิด
    รอบ 2  START = close_n/weights/best.pt  DATA = close62.yaml  NAME = close_n2  เพิ่มสายจัมเปอร์ ภาพปลายนิ้วหนีบของ (9_Make_Pinch.py)
           เพิ่มรูป C R ทรานซิสเตอร์ IC และรวมชนิดที่หน้าตาเหมือนกัน
    รอบ 3  START = close_n2/weights/best.pt  DATA = close62_r.yaml  NAME = close_n3  เพิ่มภาพหนีบ R (11_Make_R.py) เพราะรอบ 2 ยังหา R ไม่เจอ
    รอบ 4  START = close_n3/weights/best.pt  DATA = close62_r2.yaml  NAME = close_n4  เพิ่ม R ที่แถบซีด
    รอบ 5  START = close_n4/weights/best.pt  DATA = close62_vr.yaml  NAME = close_n5  EPOCHS = 2  เพิ่ม R ปรับค่าได้หลายแบบ LDR และของที่ไม่รู้จัก (13_Make_VR.py)
    รอบ 6  START = close_n5/weights/best.pt  DATA = close62_cd.yaml  NAME = close_n6  EPOCHS = 2  เพิ่ม C ไดโอด และ DHT22 หลายแบบ (15_Make_CD.py)
    รอบ 7  START = close_n6/weights/best.pt  DATA = close62_cd.yaml  NAME = close_n7  EPOCHS = 2  ทวนภาพ R ปรับค่าได้ทุกใบ เพราะรอบ 6 ลืม
    รอบ 8  START = close_n7/weights/best.pt  DATA = close62_small.yaml  NAME = close_n8  EPOCHS = 2  เพิ่มของตัวเล็กวางบนโต๊ะและผ้า (16_Make_Small.py)
เว็บใช้รอบ 3 กับรอบ 4 ช่วยกันดู ส่วนรอบ 7 ใช้เฉพาะ R ปรับค่าได้กับ LDR และรอบ 6 ใช้เฉพาะตัวเก็บประจุ ไดโอด เซนเซอร์ความชื้น
รอบ 8 ใช้แทนรอบ 6 เฉพาะของชิ้นเล็กในโหมดดูทั้งภาพ
ข้อควรรู้: เริ่มจากโมเดลที่เคยเห็นข้อสอบแล้ว คะแนนใช้ในรายงานไม่ได้ ถ้าจะรายงานให้เปลี่ยน START เป็น yolo26n.pt
"""
from ultralytics import YOLO

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RUNS = "D:/deep pro/runs"
START = RUNS + "/close_n7/weights/best.pt"
DATA = "D:/deep pro/Datasets/close62_small.yaml"
NAME = "close_n8"
EPOCHS = 2
FREEZE = 5      # ไม่แก้ 5 ชั้นแรก

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

if __name__ == "__main__":
    YOLO(START).train(data=DATA, epochs=EPOCHS, freeze=FREEZE, batch=16, imgsz=320, device="cpu", workers=0,
                      optimizer="AdamW", lr0=0.0005, warmup_epochs=0.3, mosaic=0.3, close_mosaic=1, degrees=20, flipud=0.5,
                      seed=0, project=RUNS, name=NAME, exist_ok=True)
