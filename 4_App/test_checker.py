"""ทดสอบตัวตรวจคำตอบ วิธีใช้: python test_checker.py"""
import checker
import detector

BOX, FAR = [0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.9, 0.9]


def run(frames):
    """ป้อนภาพทีละภาพ คืนผลภาพสุดท้าย แต่ละภาพ = [(ชื่อ, เปอร์เซ็นต์, กรอบ)]"""
    c, result = checker.Checker(), []
    for frame in frames:
        result = c.update([{"name": n, "conf": p, "box": b} for n, p, b in frame])
    return [(r["name"], r["state"]) for r in result]


LED, IC = ("LED-Light", 0.9, BOX), ("IC-Chip", 0.9, BOX)
tests = {
    "ภาพเดียวยังไม่ฟันธง": (run([[LED]]), [("LED-Light", "looking")]),
    "เห็นเหมือนกัน 3 ภาพ มั่นใจ": (run([[LED]] * 3), [("LED-Light", "sure")]),
    "ทายผิดแวบเดียว ไม่เปลี่ยนคำตอบ": (run([[LED]] * 3 + [[IC]]), [("LED-Light", "sure")]),
    "ตอบสลับไปมา ไม่แน่ใจ": (run([[LED], [IC], [("Diode", 0.9, BOX)], [LED], [IC]])[0][1], "unsure"),
    "เปอร์เซ็นต์ต่ำ ไม่แน่ใจ": (run([[("LED-Light", 0.5, BOX)]] * 5), [("LED-Light", "unsure")]),
    "เปลี่ยนของในมือ คำตอบต้องเปลี่ยนตาม": (run([[LED]] * 5 + [[IC]] * 3), [("IC-Chip", "sure")]),
    "กะพริบหายภาพเดียว ยังจำได้": (run([[LED]] * 3 + [[]] + [[LED]]), [("LED-Light", "sure")]),
    "หายไปภาพเดียว ยังแสดงอยู่ ไม่กะพริบ": (run([[LED]] * 5 + [[]]), [("LED-Light", "sure")]),
    "เอาออก 2 ภาพแล้วต้องหาย": (run([[LED]] * 5 + [[]] * 2), []),
    "เอาออกนานแล้วกลับมา ต้องดูใหม่": (run([[LED]] * 5 + [[]] * 3 + [[LED]]), [("LED-Light", "looking")]),
    "ของสองชิ้นแยกกันนับ": (len(run([[LED, ("LED-Light", 0.9, FAR)]] * 3)), 2),
    "ตัวสามขาชิ้นเดียว ตอบสองชื่อ นับหนึ่ง": (len(detector.no_double([{"name": "BJT-Transistor", "conf": 0.8, "box": [.1, .1, .5, .5]},
                                                                     {"name": "BJT-Transistor", "conf": 0.5, "box": [.1, .1, .5, .48]}])), 1),
    "ตัวสามขาสองชิ้น นับสอง": (len(detector.no_double([{"name": "BJT-Transistor", "conf": 0.8, "box": [.1, .1, .4, .5]},
                                                      {"name": "BJT-Transistor", "conf": 0.5, "box": [.5, .1, .8, .5]}])), 2),
    "ชื่อใน labs.json ถูกทุกตัว": ([n for lab in checker.load_labs().values() for n in lab["parts"] if n not in detector.THAI or n in checker.SAME], []),
}
bad = 0
for name, (got, want) in tests.items():
    print("ผ่าน " if got == want else "ไม่ผ่าน", name, "" if got == want else f"ได้ {got} ต้องเป็น {want}")
    bad += got != want
print(f"ผ่าน {len(tests) - bad}/{len(tests)}")
raise SystemExit(bad > 0)
