"""
ตัวตรวจคำตอบ: ไม่เชื่อ AI จากภาพเดียว ต้องตอบเหมือนกันหลายภาพก่อน

    กำลังดู     เพิ่งเห็น ยังไม่ครบจำนวนภาพ
    มั่นใจ      ใน 5 ภาพล่าสุด ตอบเหมือนกันอย่างน้อย 3 ภาพ และเปอร์เซ็นต์เฉลี่ยถึงเกณฑ์
    ไม่แน่ใจ    ตอบไม่ตรงกัน หรือเปอร์เซ็นต์ต่ำ

แล้วเทียบกับรายการของในแล็บ (labs.json) ว่าครบหรือขาดอะไร โดยนับเฉพาะตัวที่มั่นใจ
"""
import json
from collections import Counter, deque

from detector import overlap

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

LOOK_BACK = 5       # ดูย้อนหลังกี่ภาพ
NEED = 3            # ต้องตอบเหมือนกันกี่ภาพ
SURE_CONF = 0.70    # เปอร์เซ็นต์เฉลี่ยขั้นต่ำ
SAME_PLACE = 0.3    # กรอบทับกันเกินเท่านี้ ถือว่าเป็นชิ้นเดียวกันกับภาพก่อน
BLINK = 1           # หายไปแค่กี่ภาพ ยังแสดงอยู่ กรอบจะได้ไม่กะพริบ
FORGET = 3          # หายไปติดกันกี่ภาพ ถือว่าเอาออกไปแล้ว
LAB_FILE = "labs.json"
SAME = {                # หน้าตาต่างกันแต่ใช้แทนกันได้ตอนเช็กของ ค่าต้องดูเองอีกที
    "Capacitor-470mf": "Capacitor-10mf",
    "High-Voltage-Ceramic-Capacitor": "Low-Voltage-Ceramic-Capacitor",
    "MLC-Capacitor": "Low-Voltage-Ceramic-Capacitor",
    "Film-Capacitor": "Low-Voltage-Ceramic-Capacitor",
    "Trimmer-Potentiometer": "Taper-Potentiometer",
    "MOSFET": "BJT-Transistor",
    "IGBT": "BJT-Transistor",
}

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def judge(answers, need=SURE_CONF):
    """ตัดสินจากคำตอบหลายภาพ answers = [(ชื่อ, เปอร์เซ็นต์) หรือ None ถ้าภาพนั้นไม่เห็น]"""
    seen = [a for a in answers if a]
    name, votes = Counter(n for n, c in seen).most_common(1)[0]
    conf = sum(c for n, c in seen if n == name) / votes
    if votes >= NEED and conf >= need:
        state = "sure"
    elif len(answers) < NEED:
        state = "looking"
    else:
        state = "unsure"
    return name, conf, state


class Checker:
    """จำของแต่ละชิ้นข้ามภาพ ใช้ 1 ตัวต่อกล้อง 1 ตัว"""

    def __init__(self, need=SURE_CONF):
        self.need = need    # โมเดลแต่ละตัวให้คะแนนไม่เท่ากัน เกณฑ์มั่นใจจึงต่างกัน
        self.items = []     # {"box", "answers", "gone"}

    def update(self, parts):
        """รับผลของภาพใหม่ คืนรายการที่ตรวจแล้ว"""
        pairs = sorted(((overlap(item["box"], p["box"]), i, j) for i, item in enumerate(self.items)
                        for j, p in enumerate(parts)), reverse=True)
        used_items, used_parts = set(), set()
        for score, i, j in pairs:
            if score < SAME_PLACE or i in used_items or j in used_parts:
                continue
            used_items.add(i)
            used_parts.add(j)
            self.items[i].update(box=parts[j]["box"], gone=0)
            self.items[i]["answers"].append((parts[j]["name"], parts[j]["conf"]))
        for i, item in enumerate(self.items):
            if i not in used_items:
                item["gone"] += 1
                item["answers"].append(None)
        for j, p in enumerate(parts):
            if j not in used_parts:
                self.items.append({"box": p["box"], "gone": 0,
                                   "answers": deque([(p["name"], p["conf"])], maxlen=LOOK_BACK)})
        self.items = [i for i in self.items if i["gone"] < FORGET and any(i["answers"])]

        result = []
        for item in self.items:
            if item["gone"] <= BLINK:
                name, conf, state = judge(item["answers"], self.need)
                result.append({"name": name, "conf": round(conf, 3), "state": state, "box": item["box"]})
        return result


def check_photo(parts, need=SURE_CONF):
    """รูปนิ่งมีภาพเดียว โหวตไม่ได้ ใช้แค่เกณฑ์เปอร์เซ็นต์"""
    return [{**p, "state": "sure" if p["conf"] >= need else "unsure"} for p in parts]


def load_labs():
    """อ่านรายการแล็บใหม่ทุกครั้ง แก้ไฟล์แล้วรีเฟรชหน้าเว็บได้เลย

    parts = ของที่กล้องเช็กได้  values = ค่าที่ต้องใช้  also = ของที่กล้องยังไม่รู้จัก ต้องเช็กเอง"""
    with open(LAB_FILE, encoding="utf-8") as f:
        return json.load(f)
