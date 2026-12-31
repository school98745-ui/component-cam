"""
สอนโมเดล 2: หาแถบสีบนตัวต้านทาน 12 สี ใช้ภาพจาก 1_Dataset/10_Make_Bands.py

วิธีใช้: python 4_Train_Bands.py
สอนมาแล้ว 2 รอบ
    รอบ 1  START = yolo26n.pt  DATA = bands.yaml  NAME = bands_n  EPOCHS = 14  แสงดีอ่านได้ แต่รูปมือถือที่แสงเพี้ยนอ่านผิด
    รอบ 2  START = bands_n/weights/best.pt  DATA = bands2.yaml  NAME = bands_n2  เพิ่มแสงเพี้ยนและภาพหยาบ
ผลบนชุด val (ภาพแสงดี 95 รูป): รอบ 1 ถูก 65 ผิด 0   รอบ 2 ถูก 58 ผิด 6
เว็บจึงใช้รอบ 1 เพราะยอมบอกว่าอ่านไม่ได้ ดีกว่าบอกค่าผิด
ห้ามเปลี่ยนเฉดสีตอนสอน (hsv_h ต้องเป็น 0) เพราะสีคือคำตอบ
"""
from ultralytics import YOLO

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

RUNS = "D:/deep pro/runs"
START = RUNS + "/bands_n/weights/best.pt"
DATA = "D:/deep pro/Datasets/bands2.yaml"
NAME = "bands_n2"
EPOCHS = 9

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

if __name__ == "__main__":
    YOLO(START).train(data=DATA, epochs=EPOCHS, batch=16, imgsz=320, device="cpu", workers=0, optimizer="AdamW", lr0=0.0009,
                      warmup_epochs=0.5, mosaic=0, hsv_h=0, hsv_s=0.25, hsv_v=0.3, degrees=0, scale=0.2, translate=0.05, erasing=0,
                      flipud=0.5, seed=0, project=RUNS, name=NAME, exist_ok=True)
