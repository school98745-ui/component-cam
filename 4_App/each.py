"""ของหลายชิ้นในภาพเดียว กรอกค่าทีเดียวทุกตัว ไฟล์นี้แปลสิ่งที่กรอกของแต่ละตัว
กฎ: คิดจากตารางเท่านั้น ไม่เดา อ่านไม่ออกให้บอกว่าต้องกรอกแบบไหน"""
import re

import ohm
import parts
import typo

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

MAX_ROWS = 80           # กรอกได้ไม่เกินกี่ชิ้นต่อครั้ง
MAX_TEXT = 60           # ช่องหนึ่งยาวไม่เกินกี่ตัวอักษร
CAPS = {"Capacitor-10mf": "can", "Low-Voltage-Ceramic-Capacitor": "flat", "Film-Capacitor": "flat"}
POTS = ("Taper-Potentiometer", "Trimmer-Potentiometer")
# ชนิดที่ต้องมีเบอร์: คำที่ควรอยู่ในกลุ่มของเบอร์นั้น
NUMBERS = {"IC-Chip": "", "BJT-Transistor": "ทรานซิสเตอร์|มอสเฟต|เรกูเลเตอร์|เรกกูเลเตอร์|แรงดัน", "MOSFET": "มอสเฟต", "IGBT": "IGBT", "Diode": "ไดโอด|ซีเนอร์", "Zener-Diode": "ไดโอด|ซีเนอร์", "Bridge-Rectifier": "บริดจ์|ไดโอด"}

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def resistor(text):
    """สีเรียงกัน หรือค่าที่วัดมาเลย เช่น 4.7k"""
    colors = ohm.colors_in(typo.clean(text))
    if colors:
        if got := ohm.told(typo.clean(text)):
            return True, got
        return False, "สียังไม่ครบ หรือไม่ใช่ค่าที่มีขาย ใส่ 4 ถึง 5 สี เช่น น้ำตาล ดำ แดง ทอง"
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(k|m|กิโล|เค|เมก)?\s*(?:โอห์?ม|ohm|Ω|r)?", text, re.I)
    if m and float(m[1]):
        return True, ohm.show(float(m[1]) * {"k": 1e3, "กิโล": 1e3, "เค": 1e3, "m": 1e6, "เมก": 1e6}.get((m[2] or "").lower(), 1))
    return False, "ใส่สีเรียงกัน เช่น น้ำตาล ดำ แดง ทอง หรือค่าที่วัดได้ เช่น 1k"


def capacitor(text, kind):
    pf, volt, more, _ = ohm.cap_mark(text, kind)
    if not pf:
        return False, "ใส่หน่วยด้วย เช่น 1000uF 25V" if kind == "can" else "ใส่เลขบนตัว เช่น 104"
    return True, ohm.farad(pf) + more + (f" {volt:g}V" if volt else "")


def number(text, kind):
    """เบอร์บนตัว"""
    name = parts.lookup(text)
    if not name:
        return False, "ไม่มีเบอร์นี้ในตาราง ลองดูเบอร์อีกที" + parts.maybe(text)
    group = parts.TABLE[name]["group"]
    if not re.search(NUMBERS[kind], group):
        return False, f"{name} เป็น{group} ไม่ตรงกับชนิดที่เลือก"
    return True, f"{name} {parts.TABLE[name]['use']}"


def read(kind, text):
    """คืน (รู้ค่าไหม, ข้อความ)"""
    text = text.strip()[:MAX_TEXT]
    if not text:
        return False, ""
    if kind == "Resistor":
        return resistor(text)
    if kind in CAPS:
        return capacitor(text, CAPS[kind])
    if kind in POTS:
        got = ohm.pot(text, True)
        return (True, got[1]) if got else (False, "ใส่รหัสบนตัว เช่น B10K หรือ 103")
    if kind in NUMBERS:
        return number(text, kind)
    return True, text       # ของที่ไม่ต้องคิดค่า จดตามที่พิมพ์


def read_all(rows):
    """rows = [[ชนิด, ข้อความ], ...]"""
    return [dict(zip(("ok", "text"), read(str(kind), str(text)))) for kind, text in rows[:MAX_ROWS]]
