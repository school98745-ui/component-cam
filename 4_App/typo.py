"""
แก้คำที่คนพิมพ์ผิด พิมพ์ตก พิมพ์ติดกัน ก่อนส่งให้แชทตอบ

ไม่แก้เบอร์อุปกรณ์ให้เอง เพราะ BC547 กับ BC549 เป็นคนละตัว ถ้าใกล้เคียงจะถามกลับแทน
"""
import re

import detector

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

# คำเพี้ยนที่เจอบ่อย -> คำกลาง
WORDS = [
    (r"เบอ(?!ร)|เบอร(?!์)", "เบอร์"), (r"โอมห์|โอหม์|โอหม(?!์)|โอม(?![า-ูเ-ไ])", "โอห์ม"), (r"(?<!อะ)(?<!เท่า)(?<!อย่าง)(?<!กำ)(?:อา|อ)?ไร(?![่้])", "อะไร"),
    (r"ยังงัย|ยังไงง+|ยางไง", "ยังไง"), (r"(?<!ย)งัย", "ไง"), (r"คบ(?=ยัง|ไหม|มั้ย|ป่าว|ปะ|หรือ|รึ)", "ครบ"),
    (r"แอลอีดี|แอลอีดิ", "LED "), (r"(?<=\d)\s*เค(?![ก-๙])", "k"), (r"(ตาราง|แถบ|รหัส|โค้ด)สิ", r"\1สี"), (r"คืออะ(?!ไ)|คืออะไ(?!ร)", "คืออะไร"),
    (r"คาปาซิ[สต]*เตอร์?์?|คาปาซิเตอ", "ตัวเก็บประจุ"), (r"มอสเฟส|มอสเฟ็ต|มอสเฟด|มอดเฟต|มอสเฟท|mosfet", "มอสเฟต"), (r"รีซิสเตอร์?์?|resistor", "ตัวต้านทาน"),
    (r"(?<!\S)(?:สม|ส่ม|ส้้ม)(?!\S)", "ส้ม"), (r"(?<=[ก-๙])(?:ไห|ไหห+ม|ไมห|หไม|ไหมม+|ไม)$", "ไหม"),
]
ENGLISH = {"black": "ดำ", "brown": "น้ำตาล", "red": "แดง", "orange": "ส้ม", "yellow": "เหลือง", "green": "เขียว", "blue": "น้ำเงิน", "violet": "ม่วง",
           "purple": "ม่วง", "grey": "เทา", "gray": "เทา", "white": "ขาว", "gold": "ทอง", "silver": "เงิน"}
COLORS = ["น้ำตาล", "น้ำเงิน", "เหลือง", "เขียว", "ม่วง"]
SHORT_COLORS = "ดำ|แดง|ส้ม|เทา|ขาว|ทอง|เงิน"
LONG = 6            # คำยาวตั้งแต่กี่ตัวอักษรถึงจะเดาให้ คำสั้นเดาแล้วพลาดง่าย เช่น ขาด กับ ขาว
# ลืมเปลี่ยนภาษา: ปุ่มเดียวกันบนแป้นไทย
KEYS = dict(zip("1234567890-=qwertyuiop[]\\asdfghjkl;'zxcvbnm,./QWERTYUIOP{}|ASDFGHJKL:\"ZXCVBNM<>?!@#$%^&*()_+",
                "ๅ/-ภถุึคตจขชๆไำพะัีรนยบลฃฟหกดเ้่าสวงผปแอิืทมใฝ๐\"ฎฑธํ๊ณฯญฐ,ฅฤฆฏโฌ็๋ษศซ.()ฉฮฺ์?ฒฬฦ+๑๒๓๔ู฿๕๖๗๘๙"))
COMMON = "อะไร|ตัวนี้|อันนี้|ขาด|กี่|ไหม|มั้ย|ยังไง|เบอร์|เท่าไหร่|ต้องใช้|ตาราง|แต่ละ"

# วลีที่คนใช้ถามบ่อย พิมพ์พลาด 1 จุดก็แก้ให้
PHRASES = ["คืออะไร", "ทำอะไร", "ใช้ทำอะไร", "ใช้ยังไง", "ต่อยังไง", "ทำงานยังไง", "ต่างกันยังไง", "อ่านยังไง", "เบอร์อะไร", "ขาดอะไร", "ต้องใช้อะไร", "มีอะไรบ้าง",
           "อะไรบ้าง", "ตัวนี้", "อันนี้", "ของครบ", "ครบยัง", "แต่ละสี", "ตารางสี", "สีอะไร", "แต่ละขา", "เท่าไหร่", "กี่โอห์ม", "กี่ตัว", "จ่ายกระแส", "แรงดัน", "หน้าที่",
           "จุดเด่น", "ข้อจำกัด", "วงจรนี้", "แล็บนี้", "ตอนนี้", "ปรับค่าได้", "วอลลุ่ม"]

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

NAMES = {re.sub(r" \(.*\)", "", t) for t in detector.THAI.values()} | {"ทรานซิสเตอร์", "ตัวเก็บประจุ", "ตัวต้านทาน", "มอสเฟต", "ดาต้าชีต", "ขีดจำกัด", "คลาดเคลื่อน"}
NAMES = sorted((n for n in NAMES if (len(n) >= LONG or n == "ไดโอด") and re.fullmatch(r"[ก-๙]+", n)), key=len, reverse=True)


def distance(a, b):
    """ต้องแก้กี่ตัวอักษร a ถึงจะเป็น b (สลับสองตัวติดกันนับเป็น 1)"""
    for i in range(len(a) - 1):
        if len(a) == len(b) and a[:i] + a[i + 1] + a[i] + a[i + 2:] == b:
            return 1
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (x != y))
    return row[-1]


def fix_long(text, word, allow):
    """หาช่วงในประโยคที่เกือบเหมือนคำนี้ แล้วแก้ให้ถูก"""
    if word in text:
        return text
    best = None
    # เริ่มตรงตัวอักษรแรก หรือตัวแรกผิดแต่ตัวที่สองถูก
    starts = {m.start() for m in re.finditer(re.escape(word[0]), text)} | {max(0, m.start() - k) for m in re.finditer(re.escape(word[1]), text) for k in (0, 1)}
    for start in sorted(starts):
        for size in range(len(word) - allow, len(word) + allow + 1):
            part = text[start:start + size]
            if len(part) == size and " " not in part and (d := distance(part, word)) <= allow:
                key = (d, part[-1] != word[-1], -size if d == 1 else size)
                if best is None or key < best[0]:
                    best = (key, start, size)
    return text if best is None else text[:best[1]] + word + text[best[1] + best[2]:]


def clean(text):
    """คืนประโยคที่แก้คำผิดแล้ว"""
    if not re.search(r"[ก-๙]", text) and len(text) >= 5:       # ลืมเปลี่ยนภาษา
        thai = "".join(KEYS.get(c, c) for c in text)
        if re.search(COMMON, thai) or any(n in thai for n in NAMES):
            text = thai
    text = re.sub(r"\s+", " ", text).strip().replace("เเ", "แ")
    text = re.sub(r"ํ([่-๋]?)า", r"\1ำ", text)              # สระอำที่พิมพ์แยก
    text = re.sub(r"ำ([่-๋])", r"\1ำ", text)
    text = re.sub(r"([ก-๙a-zA-Z])\1{2,}", r"\1", text)         # อะไรรรร -> อะไร
    text = re.sub(r"([ะ-ฺ็-๎])\1+", r"\1", text)             # สระกับวรรณยุกต์กดเบิ้ล
    text = re.sub(r"(น้?ำ) (?=ตา[ลน]|เงิน)", r"\1", text)      # น้ำ ตาล -> น้ำตาล
    glued = "(?:" + "|".join(ENGLISH) + ")"                    # brownblackred -> brown black red
    text = re.sub(rf"(?<![a-z]){glued}{{2,}}(?![a-z])", lambda m: re.sub(glued, r"\g<0> ", m[0], flags=re.I).strip(), text, flags=re.I)
    for wrong, right in WORDS:
        text = re.sub(wrong, right, text, flags=re.I)
    if len(re.findall(r"(?<![a-z])(?:" + "|".join(ENGLISH) + r")(?![a-z])", text, re.I)) >= 2:
        for e, t in ENGLISH.items():
            text = re.sub(rf"(?<![a-z]){e}(?![a-z])", t, text, flags=re.I)
    for name in NAMES:
        text = fix_long(text, name, 2 if len(name) >= 10 else 1)
    for phrase in sorted(PHRASES, key=len, reverse=True):
        # มีวลีที่ถูกอยู่แล้วในช่วงนั้น ไม่ต้องไปแก้ทับ เช่น ทำอะไร กับ ใช้ทำอะไร
        new = fix_long(text, phrase, 1)
        if new != text and not any(p in text and p not in new for p in PHRASES + NAMES):
            text = new
    # สี เดาให้เฉพาะตอนที่กำลังพิมพ์สีหลายสี กัน เขียน เป็น เขียว
    every = SHORT_COLORS + "|" + "|".join(COLORS)
    if len(re.findall(every, text)) >= 2:
        text = re.sub(rf"({every})\s*ๆ", r"\1 \1 ", text)
        parts = re.split(rf"({every}|\s+)", text)
        text = "".join(next((c for c in COLORS if 4 <= len(p) <= len(c) + 1 and distance(p, c) <= 1), p) for p in parts)
    return text
