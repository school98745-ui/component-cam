"""ทดสอบการซูมกรอบ การตัดของที่เห็นไม่ครบ และการเก็บรูปสอน   วิธีใช้: python test_web.py"""
import importlib
import os
import tempfile

import detector
import each

web = importlib.import_module("1_Web")
web.SAVE_DIR = tempfile.mkdtemp()


def part(name, *box):
    return {"name": name, "conf": 0.9, "box": list(box)}


PIECE = "1700000000000"
tests = {
    "ไม่ซูม ตำแหน่งเดิม": (web.move_box([.1, .2, .3, .4], [0, 0, 1]), [.1, .2, .3, .4]),
    "ซูมออก 2 เท่า ของตรงกลางยังอยู่ตรงกลาง": (web.move_box([.4, .4, .6, .6], [-.5, -.5, 2]), [.3, .3, .7, .7]),
    "ทรานซิสเตอร์ล้นขอบล่าง ยังไม่เชื่อ": (detector.cut_off(part("BJT-Transistor", .3, .3, .7, 1.0)), True),
    "ทรานซิสเตอร์เห็นทั้งตัว ใช้ได้": (detector.cut_off(part("BJT-Transistor", .3, .3, .7, .8)), False),
    "สายไฟล้นขอบได้": (detector.cut_off(part("Jumper-Wire", 0, .3, 1, .8)), False),
    "เก็บรูปได้": (web.save("Resistor", PIECE, 1, b"x") and os.path.exists(f"{web.SAVE_DIR}/Resistor/{PIECE}/001.jpg"), True),
    "ชื่อชนิดแปลก ไม่เก็บ": (web.save("../x", PIECE, 1, b"x"), False),
    "ชื่อรอบแปลก ไม่เก็บ": (web.save("Resistor", "../../a", 1, b"x"), False),
    "เกินจำนวน ไม่เก็บ": (web.save("Resistor", PIECE, web.SAVE_MAX + 1, b"x"), False),
    "ผู้เชี่ยวชาญมั่นใจว่า R ปรับค่าได้ ใช้แทนคำตอบเดิม": ([p["name"] for p in detector.ask_expert([part("RFID-Scanner", 0, 0, 1, 1)], [part("Trimmer-Potentiometer", 0, 0, 1, 1)], [])], ["Trimmer-Potentiometer"]),
    "ผู้เชี่ยวชาญไม่ยืนยัน ถือว่าไม่มั่นใจ": (detector.ask_expert([part("LDR-Sensor", 0, 0, 1, 1)], [], [])[0]["conf"] < detector.CLOSE_SURE, True),
    "ผู้เชี่ยวชาญพูดเรื่องอื่น ไม่ฟัง": ([p["name"] for p in detector.ask_expert([part("Resistor", 0, 0, 1, 1)], [part("Diode", 0, 0, 1, 1)], [part("Taper-Potentiometer", 0, 0, 1, 1)])], ["Resistor"]),
    "ผู้เชี่ยวชาญ C มั่นใจ ใช้แทนคำตอบเดิม": ([p["name"] for p in detector.ask_expert([part("BJT-Transistor", 0, 0, 1, 1)], [], [part("Diode", 0, 0, 1, 1)])], ["Diode"]),
    "โมเดลเดิมมั่นใจ C และผู้เชี่ยวชาญไม่ค้าน": (detector.ask_expert([part("Capacitor-10mf", 0, 0, 1, 1)], [], [])[0]["conf"], 0.9),
    "กรอกสี R": (each.read("Resistor", "น้ำตาล ดำ แดง ทอง"), (True, "1 kΩ ±5%")),
    "สีไม่ครบ ไม่คิดให้": (each.read("Resistor", "น้ำตาล ดำ")[0], False),
    "กระป๋องไม่มีหน่วย ไม่เดา": (each.read("Capacitor-10mf", "470")[0], False),
    "เลขเซรามิก": (each.read("Low-Voltage-Ceramic-Capacitor", "104"), (True, "100 nF")),
    "เบอร์ไม่ตรงชนิด ต้องเตือน": (each.read("Diode", "NE555")[0], False),
    "เว้นว่างได้": (each.read("Diode", " "), (False, "")),
    "กรอกหลายตัวพร้อมกัน": ([r["ok"] for r in each.read_all([["Diode", "1N4007"], ["Diode", ""], ["IC-Chip", "NE555"]])], [True, False, True]),
    "แบ่งช่องแล้วคลุมทั้งภาพ": (max(x + z for x, y, z in detector.slices(__import__("numpy").zeros((480, 640, 3)))), 640),
    "กรอบเล็กอยู่ในกรอบใหญ่ นับเป็นชิ้นเดียว": (round(detector.inside([0, 0, 1, 1], [0.2, 0.2, 0.4, 0.4]), 2), 1.0),
    "ผู้เชี่ยวชาญ 2 ตัวขัดกัน ไม่มั่นใจ": (detector.ask_expert([], [part("LDR-Sensor", 0, 0, 1, 1)], [{**part("Diode", 0, 0, 1, 1), "conf": 0.46}])[0]["conf"] < detector.CLOSE_SURE, True),
}
bad = 0
for name, (got, want) in tests.items():
    print("ผ่าน " if got == want else "ไม่ผ่าน", name, "" if got == want else f"ได้ {got}")
    bad += got != want
print(f"ผ่าน {len(tests) - bad}/{len(tests)}")
raise SystemExit(bad > 0)
