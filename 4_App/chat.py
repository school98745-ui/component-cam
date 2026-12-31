"""
แชท: ถามเรื่องของที่กล้องเห็นได้ ตอบด้วย AI ที่รันในเครื่อง (Qwen ผ่าน Ollama)

AI ไม่ได้เห็นภาพเอง เราส่งผลที่ตัวตรวจสรุปแล้วไปให้ AI เรียบเรียงเป็นคำตอบ
จากนั้นตรวจคำตอบอีกรอบ ถ้าพูดถึงของหรือตัวเลขที่ไม่มีในข้อมูล จะไม่ใช้ และตอบเป็นสรุปแทน
ถ้า AI ไม่ได้เปิดอยู่ ก็ตอบเป็นสรุปแทนเหมือนกัน
"""
import json
import re
import threading
import urllib.request

import detector
import ohm
import parts
import typo

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

MODEL = "qwen3.5:2b"
AI_URL = "http://127.0.0.1:11434/api/chat"
WAIT = 120              # รอ AI นานสุดกี่วินาที
MAX_QUESTION = 300      # คำถามยาวสุดกี่ตัวอักษร

RULES = """คุณคือผู้ช่วยเช็กอุปกรณ์อิเล็กทรอนิกส์ในแล็บ ตอบภาษาไทย สั้น ไม่เกิน 3 ประโยค
ใช้เฉพาะข้อมูลที่ให้เท่านั้น ห้ามเดา ห้ามเพิ่มชื่ออุปกรณ์ ค่า หรือตัวเลขเอง
ของที่ไม่แน่ใจต้องบอกว่าไม่แน่ใจ ถ้าข้อมูลไม่มีคำตอบ ให้ตอบคำเดียวว่า ไม่มีข้อมูล"""
# ตัวอย่างให้ AI ดูก่อนตอบ (few-shot) ข้อที่ข้อมูลไม่มีคำตอบต้องตอบว่า ไม่มีข้อมูล
EXAMPLES = [("หน้าที่ของบัซเซอร์: ส่งเสียงเมื่อมีไฟ", "บัซเซอร์ใครเป็นคนคิด", "ไม่มีข้อมูล"),
            ("หน้าที่ของบัซเซอร์: ส่งเสียงเมื่อมีไฟ", "ช่วยเล่าเรื่องบัซเซอร์หน่อย", "บัซเซอร์คือตัวส่งเสียง จะดังเมื่อมีไฟเข้าครับ"),
            ("หน้าที่ของสวิตช์: ต่อหรือตัดวงจร", "สวิตช์ทนได้กี่ครั้ง", "ไม่มีข้อมูล")]
NO_DATA = "เรื่องนี้ผมไม่มีข้อมูล จึงไม่ขอเดา"
NOT_OURS = r"ราคา|กี่บาท|ซื้อ|ยี่ห้อ(ไหน|อะไร|ใด)|ใคร.*(คิด|สร้าง|ผลิต|ออกแบบ|ประดิษฐ์)|คะแนน|อากาศ"     # เรื่องที่รู้แน่ว่าไม่มีในข้อมูล ไม่ต้องส่งให้ AI
BROKEN = r"ทำไม.*ไม่(ติด|ทำงาน|หมุน|ดัง|เดิน)|ไฟไม่ติด|(เสีย|พัง|ไหม้)(ไหม|มั้ย|รึ|หรือ|ปะ|ยัง)"

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

with open("parts_info.json", encoding="utf-8") as f:
    INFO = json.load(f)

SHORT = {name: re.sub(r" \(.*\)", "", thai) for name, thai in detector.THAI.items()}
USUAL = {"Sonar-Sensor": "HC-SR04", "Motion-Sensor": "HC-SR501"}      # ถามชื่อเซนเซอร์เฉยๆ ใช้รุ่นที่นิยม
HAS_NUMBER = ("IC-Chip", "BJT-Transistor", "MOSFET", "IGBT", "Diode", "Zener-Diode", "Bridge-Rectifier")     # ของที่หน้าตาเหมือนกันแต่ต่างเบอร์ กล้องอ่านเบอร์ไม่ออก
# แบบเดียวกันทุกตัว: มั่นใจแค่ไหนก็บอกแค่นั้น อ่านตัวหนังสือไม่ออกให้ถามคน  ชนิด: (ขออะไร, ตัวอย่าง)
ASK = {"IC-Chip": ("เบอร์", "NE555 หรือ 7805"), "BJT-Transistor": ("เบอร์", "BC547 หรือ IRF540N"), "MOSFET": ("เบอร์", "IRF540N"), "IGBT": ("เบอร์", "IRG4PC40"),
       "Diode": ("เบอร์", "1N4007 หรือ 1N4148"), "Zener-Diode": ("เบอร์", "1N4733A"), "Bridge-Rectifier": ("เบอร์", "DB107"),
       "Capacitor-10mf": ("ค่า", "1000uF 25V"), "Low-Voltage-Ceramic-Capacitor": ("เลข", "104"), "Film-Capacitor": ("เลข", "104J"),
       "Taper-Potentiometer": ("รหัส", "B10K"), "Trimmer-Potentiometer": ("รหัส", "103")}
TYPES = {       # มีกี่แบบ ดูจากหน้าตา
    r"ไดโอด|diode": "ไดโอดที่เจอบ่อยในแล็บ ดูจากหน้าตา\n- ตัวดำแถบเงิน: เรียงกระแส เช่น 1N4007 (1A) ตัวใหญ่ 1N5408 (3A)\n- ตัวดำแถบเงินเหมือนกันแต่เป็นชอตต์กี: เช่น 1N5819 แรงดันตกน้อย ต้องดูเบอร์"
        "\n- แก้วส้มแดงแถบดำ: 1N4148 หรือซีเนอร์ เช่น 1N4733A หน้าตาเหมือนกัน ต้องดูเบอร์\n- แก้วใส: เจอร์เมเนียม เช่น 1N34A\n- ตัวใสมี 2 ขาแล้วเปล่งแสง: LED\n- 4 ขา: บริดจ์\nแบบ 2 ขาที่มีแถบ แถบคือขั้วลบ",
    r"ตัวเก็บประจุ|คาปา|capacitor|(?<![a-z])c(?![a-z])": "ตัวเก็บประจุที่เจอบ่อย ดูจากหน้าตา\n- กระป๋อง (อิเล็กโทรไลต์): มีขั้ว แถบคือขั้วลบ พิมพ์ค่าเป็น µF กับ V\n- เซรามิกแผ่นกลมแบน: ไม่มีขั้ว พิมพ์เลข เช่น 104"
        "\n- เซรามิกหลายชั้น (MLCC): เม็ดเล็ก สีเหลืองหรือฟ้า ไม่มีขั้ว อ่านเลขเหมือนกัน\n- ฟิล์ม: ก้อนเหลี่ยมหรือแบนเงา ไม่มีขั้ว ค่านิ่ง\n- แทนทาลัม: หยดน้ำ มีขั้ว เครื่องหมาย + คือขั้วบวก"}
HAS_CODE = ("Taper-Potentiometer", "Trimmer-Potentiometer")      # R ปรับค่าได้ รู้ชนิดแล้วแต่ต้องอ่านรหัสบนตัวถึงรู้ค่า
ASK_CODE = "ช่วยพิมพ์รหัสบนตัวมาหน่อยได้ไหม เช่น B10K หรือ 103 จะได้บอกว่ากี่โอห์ม ถ้ามองไม่เห็นก็บอกว่าไม่เห็นได้เลย"
one_question = threading.Lock()     # เครื่องไม่มีการ์ดจอ ตอบทีละคำถาม


def names_in(text):
    """หาชื่ออุปกรณ์ในข้อความ ดูชื่อยาวก่อน จะได้ไม่เห็น LED ในคำว่า OLED"""
    words = {}
    for name, short in SHORT.items():
        for word in (short, name, name.replace("-", " ")):
            words.setdefault(word.lower(), set()).add(short)
    text, found = text.lower(), set()
    for word in sorted(words, key=len, reverse=True):
        pattern = re.escape(word)
        if word[0].isascii():
            pattern = r"(?<![a-z0-9])" + pattern
        if word[-1].isascii():
            pattern += r"(?![a-z0-9])"
        text, count = re.subn(pattern, " ", text)
        if count:
            found |= words[word]
    return found


def numbers_in(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def summary(seen, lab, found):
    """สรุปผลตรวจ ใช้โค้ดล้วน จึงตรงกับที่เห็นบนจอเสมอ"""
    lines = []
    for state, title in (("sure", "เห็นแน่ใจ"), ("unsure", "ไม่แน่ใจ อาจเป็น"), ("looking", "กำลังดูอยู่")):
        some = [f"{detector.THAI[n]} {c} ตัว" for n, s, c in seen if s == state]
        if some:
            lines.append(f"{title}: " + ", ".join(some))
    if not seen:
        lines.append("ตอนนี้ยังไม่เห็นอุปกรณ์")
    if lab:
        lack = [f"{detector.THAI.get(n, n)} {want - found.get(n, 0)} ตัว" for n, want in lab.items() if found.get(n, 0) < want]
        lines.append("แล็บนี้ยังขาด: " + ", ".join(lack) if lack else "แล็บนี้ของครบแล้ว")
    return "\n".join(lines)


def make_facts(question, seen, lab, found):
    """ข้อมูลทั้งหมดที่ AI ใช้ตอบได้"""
    asked = {n for n, short in SHORT.items() if short in names_in(question)}
    here = {n for n, s, c in seen}
    lines = [summary(seen, lab, found)]
    not_here = {SHORT[n] for n in asked} - {SHORT[n] for n in here}
    if not_here:
        lines.append("ตอนนี้กล้องไม่เห็น: " + ", ".join(sorted(not_here)))
    for name in sorted(here | asked | set(lab)):
        if name in INFO:
            lines.append(f"หน้าที่ของ{detector.THAI[name]}: {INFO[name]}")
    for name in parts.numbers_asked(question)[0]:
        lines.append(f"เบอร์ {name}: {parts.TABLE[name]['use']} ({parts.TABLE[name].get('description', '')})")
    if re.search(r"ค่า|เบอร์|อ่าน", question):
        lines.append("ระบบยังอ่านค่าโอห์ม ค่าความจุ และเบอร์บนตัวอุปกรณ์ไม่ได้")
    return "\n".join(lines)


def is_safe(answer, facts, question, seen):
    """คำตอบต้องไม่มีของหรือตัวเลขที่เราไม่ได้ให้ไป"""
    if not answer or names_in(answer) - names_in(facts) - names_in(question):
        return False
    if numbers_in(answer) - numbers_in(facts) or re.search(r"ขา(ที่)?\s*\d", answer):      # เรื่องเลขขาให้ตารางตอบเท่านั้น
        return False
    # คำอังกฤษที่ไม่อยู่ในข้อมูล เช่น ชื่อคนหรือชื่อรุ่น แปลว่า AI แต่งเอง
    if set(re.findall(r"[a-z]{2,}", answer.lower())) - set(re.findall(r"[a-z]{2,}", (facts + question).lower())):
        return False
    # ของที่กล้องยังไม่แน่ใจ ห้ามพูดเหมือนแน่ใจ
    if names_in(answer) & {SHORT[n] for n, state, c in seen if state != "sure"} and not re.search(r"ไม่(แน่|มั่น)ใจ|อาจ|กำลังดู|ขาด", answer.split("\n")[0]):
        return False
    # บอกว่ามีหรือเห็น ของที่กล้องไม่ได้เห็น
    here = {SHORT[n] for n, s, c in seen}
    have = re.search(r"(?<!ไม่)(มี|เห็น|พบ)(?!ไว้|หน้าที่|ขั้ว)(.*?)(ขาด|ไม่|ยัง|$)", answer, re.M)
    if have and names_in(have[2]) - here:
        return False
    # ถามว่ามีไหม ทั้งที่กล้องไม่เห็น คำตอบต้องมีคำปฏิเสธ
    asks_have = re.search(r"มี|เห็น|เจอ", question) and re.search(r"ไหม|มั้ย|มัย|หรือ|รึ|ปะ|ป่าว|กี่", question)
    if asks_have and names_in(question) - here and not re.search(r"ไม่|ยัง", answer):
        return False
    return True


def ask_number(seen):
    """เห็นไอซีหรือทรานซิสเตอร์ แต่ไม่รู้เบอร์ ขอให้คนพิมพ์บอก ไม่เดาเบอร์เอง"""
    here = {n: SHORT[n] for n, state, c in seen if n in HAS_NUMBER}
    return f"ผมมองเบอร์บนตัว{' หรือ'.join(dict.fromkeys(here.values()))}ไม่ค่อยเห็นครับ ช่วยพิมพ์เบอร์บนตัวมาได้ไหม เช่น {ASK[next(iter(here))][1]}" if here else ""


def cap_kind(seen):
    """ถือตัวเก็บประจุอยู่ไหม คืน can (กระป๋อง) flat (เซรามิกหรือฟิล์ม) หรือคำว่าง"""
    here = {n for n, state, c in seen}
    return "can" if "Capacitor-10mf" in here else "flat" if here & {"Low-Voltage-Ceramic-Capacitor", "Film-Capacitor"} else ""


def ask_code(seen):
    """เห็น R ปรับค่าได้ แต่อ่านรหัสไม่ออก ขอให้คนพิมพ์บอก"""
    here = [n for n, state, c in seen if n in HAS_CODE]
    return f"ตัวนี้คือ{detector.THAI[here[0]]} แต่ผมอ่านรหัสบนตัวไม่ออก {ASK_CODE}" if here else ""


def only_number(question):
    """พิมพ์มาแค่เบอร์ เช่น "NE555" หรือ "เบอร์ 7805 ครับ" """
    rest = re.sub(r"[A-Za-z0-9.\-]*\d{2}[A-Za-z0-9.\-]*", "", question)
    return not re.sub(r"เบอร์|ไอซี|\bic\b|ทรานซิสเตอร์|มอสเฟต|\bmosfet\b|คือ|เป็น|ตัวนี้|อันนี้|มัน|ครับ|คับ|ค่ะ|คะ|นะ|จ้า|ของ|บนตัว|เขียนว่า|[\s.,]", "", rest, flags=re.I)


def told_kind(question):
    """คนตอบมาสั้นๆ ว่าของที่ถือคืออะไร หรือตอบว่าไม่รู้ ให้ขอข้อมูลที่ยังขาด ถ้าไม่ใช่แบบนี้คืน None"""
    small = r"คือ|เป็น|ตัวนี้|อันนี้|มัน|น่าจะ|ครับ|คับ|ค่ะ|คะ|นะ|จ้า|เลย|[\s.,]"
    rest = re.sub(small, "", question, flags=re.I)
    if re.fullmatch(r"(ผม|เรา)?(ก็)?(ไม่(รู้|ทราบ|แน่ใจ|มั่นใจ|มีเบอร์|เห็นเบอร์)|(มอง|อ่าน)ไม่(เห็น|ออก|ได้|ชัด))(เบอร์|สี|เหมือนกัน|บนตัว)*", rest):
        return "ไม่เป็นไรครับ ผมจะไม่เดา ลองหมุนให้เห็นตัวหนังสือหรือแถบสี เปิดไฟเพิ่ม หรือใช้กล้องมือถือซูมดู แล้วค่อยพิมพ์มา"
    if re.fullmatch(r"(ตัวต้านทาน|r)?(แบบ)?(ปรับ(ค่า)?(ได้)?|หมุน(ได้)?|วอลลุ่ม|วอลุ่ม|โพเทนชิโอมิเตอร์|ทริมพอต|เกือกม้า|พอต)", rest, re.I):
        return f"รับทราบครับ คุณบอกว่าเป็น R ปรับค่าได้ {ASK_CODE}"
    kinds = {"diode": "ไดโอด", "zener": "ซีเนอร์ไดโอด", "ซีเนอร์": "ซีเนอร์ไดโอด", "ic": "ไอซี", "mosfet": "มอสเฟต", "transistor": "ทรานซิสเตอร์", "r": "ตัวต้านทาน", "รีซิสเตอร์": "ตัวต้านทาน"}
    kind = kinds.get(rest.lower(), rest)
    if kind == "ตัวต้านทาน":
        return "รับทราบครับ คุณบอกว่าเป็นตัวต้านทาน ช่วยบอกสีเรียงจากซ้ายไปขวาด้วย เช่น น้ำตาล ดำ แดง ทอง จะได้คิดค่าให้"
    if kind in ("ไอซี", "มอสเฟต", "ทรานซิสเตอร์", "ไดโอด", "ซีเนอร์ไดโอด", "บริดจ์ไดโอด"):
        return f"รับทราบครับ คุณบอกว่าเป็น{kind} ช่วยพิมพ์เบอร์บนตัวด้วย จะได้บอกว่าใช้ทำอะไรและแต่ละขาคืออะไร"
    return None


def quick(question, seen, lab, found, values, how):
    """คำถามที่ผลกล้องตอบได้ตรงๆ ใช้โค้ดตอบ แม่นกว่าให้ AI เรียบเรียง ถ้าไม่ใช่คำถามแบบนี้คืน None"""
    asked = names_in(question)
    if re.search(r"เบอร์(อะ?ไร|ไหน|ไร)", question) and ask_number(seen):
        return ask_number(seen)
    if {"ทรานซิสเตอร์", "มอสเฟต"} <= {a.split(" ")[0] for a in asked} and re.search(r"ต่าง|เหมือน|แยก|ดูยังไง", question):
        return ("หน้าตาเหมือนกันมาก ดูด้วยตาแยกไม่ได้ ต้องดูเบอร์บนตัว\nทรานซิสเตอร์ (BJT): คุมด้วยกระแสที่ขา B ขาชื่อ B C E เช่น BC547 2N2222"
                "\nมอสเฟต: คุมด้วยแรงดันที่ขา G แทบไม่กินกระแส ขาชื่อ G D S เช่น IRF540N 2N7000\nพิมพ์เบอร์มาได้เลย เดี๋ยวบอกขากับขีดจำกัดให้")
    if not asked and re.search(r"(ตัว|อัน|ชิ้น|พวก)(นี้|นี่|เนี่ย)", question):      # หมายถึงของที่อยู่หน้ากล้อง
        asked = {SHORT[n] for n, state, c in seen}
        if not asked:
            return "ตอนนี้กล้องยังไม่เห็นอุปกรณ์"
        if re.search(r"อะไร", question):
            return summary(seen, {}, {}) + "\n\n" + "\n".join(dict.fromkeys(f"{detector.THAI[n]}: {INFO[n]}" for n, state, c in seen)) + ("\n\n" + ask_number(seen) if ask_number(seen) else "")
    if re.search(r"ทำงานยังไง|ทำงานอย่างไร|หลักการ|ทำงานไง", question) and not asked:
        return how or "ยังไม่ได้เลือกแล็บ เลือกแล็บก่อนแล้วจะบอกได้"
    if re.search(r"ต่อ(ยัง|อย่าง|ไง|กับ|ขั้ว|วงจร|ผิด|กลับ)|วิธีต่อ|ขั้ว", question):
        return "ไม่มีข้อมูลการต่อเรื่องนี้ จึงไม่ขอเดา" + (" กดดูวงจรต้นทางในกรอบเช็กของตามแล็บได้" if lab else "")
    if re.search(r"ต้องใช้|ต้องมี|เตรียมอะไร|ใช้ของอะไร", question) and not asked:
        return "แล็บนี้ต้องใช้\n" + "\n".join("- " + v for v in values) if values else "ยังไม่ได้เลือกแล็บ เลือกแล็บก่อนแล้วจะบอกได้"
    if re.search(r"ครบ|ขาด|ของพร้อม|พร้อมทำ|พร้อมหรือ|หยิบ.*เพิ่ม", question) and not asked:
        return summary(seen, lab, found).split("\n")[-1] if lab else "ยังไม่ได้เลือกแล็บ เลือกแล็บก่อนแล้วจะบอกได้"
    # สรุปสิ่งที่เห็น ใช้ผลกล้องตรงๆ เพราะลองแล้ว AI เรียบเรียงผิด เอาของที่ขาดไปบอกว่ามี
    if re.search(r"สรุป|ที่เห็น|เห็นอะไร|มีอะไรบ้าง|อยู่บ้าง|ไม่แน่ใจ|ไม่มั่นใจ", question) and not asked:
        return summary(seen, lab, found)
    if re.search(r"(เล่า|อธิบาย|แนะนำ|รู้จัก)|คือ(อะไร|ไร)", question) and asked and not re.search(r"ประวัติ|เทียบ|ต่าง|กับ|ทำไม", question):
        return "\n".join(dict.fromkeys(f"{detector.THAI[n]}: {INFO[n]}" for n in INFO if SHORT[n] in asked))
    if not asked:
        return None
    if re.search(r"โอห์ม|ความจุ|ค่าเท่า|กี่ค่า|ฟารัด", question):
        need = [v for v in values if any(a in v for a in asked)]
        return "กล้องยังอ่านค่าบนตัวอุปกรณ์ไม่ได้" + ("\nแล็บนี้ต้องใช้\n" + "\n".join("- " + v for v in need) if need else "")
    if re.search(r"ใช้ทำ|ทำอะไร|คืออะไร|หน้าที่", question):
        return "\n".join(dict.fromkeys(f"{detector.THAI[n]}: {INFO[n]}" for n in INFO if SHORT[n] in asked))
    if re.search(r"มี|เห็น|เจอ", question) and re.search(r"ไหม|มั้ย|มัย|หรือ|รึ|ปะ|ป่าว|กี่", question) and not re.search(r"วิธี|ต่อ|ควร|ต้อง|ถ้า|หาก", question):
        lines = []
        for a in sorted(asked):
            count = {s: sum(c for n, state, c in seen if SHORT[n] == a and state == s) for s in ("sure", "unsure", "looking")}
            maybe = count["unsure"] + count["looking"]
            some = ([f"เห็น{a} {count['sure']} ตัว"] if count["sure"] else []) + ([f"มีอีก {maybe} ตัวที่อาจเป็น{a} แต่ยังไม่แน่ใจ"] if maybe else [])
            lines.append(" และ".join(some) if some else f"ตอนนี้ไม่เห็น{a}")
        return "\n".join(lines)
    return None


def ask_ai(question, facts):
    body = {"model": MODEL, "stream": False, "think": False, "keep_alive": "5m",
            "options": {"temperature": 0, "num_predict": 200, "num_ctx": 4096},
            "messages": [{"role": "system", "content": RULES}]}
    for data, ask, answer in [*EXAMPLES, (facts, question, "")]:
        body["messages"].append({"role": "user", "content": f"ข้อมูล:\n{data}\n\nคำถาม: {ask}"})
        if answer:
            body["messages"].append({"role": "assistant", "content": answer})
    request = urllib.request.Request(AI_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=WAIT) as r:
        return json.load(r)["message"]["content"].strip()


def reply(question, seen, lab, found, values=(), how="", last="", ohm_seen="", told=""):
    # ของที่กล้องเช็กได้แต่ไม่มีค่าให้ดู เช่น LED เบรดบอร์ด ใส่ให้ครบด้วย
    values = list(values) + [f"{SHORT[n]} {c} ตัว" for n, c in lab.items() if values and n in SHORT and SHORT[n] not in names_in(" ".join(values)) and n not in ("BJT-Transistor", "MOSFET")]
    """คืน (คำตอบ, มาจากไหน, ดาต้าชีต) มาจาก ai / check / table / summary / off"""
    question = parts.join_name(typo.clean(question))
    if text := ohm.answer(question):        # แถบสีกับค่าโอห์ม คิดจากตาราง
        return text, "color", []
    if re.search(NOT_OURS, question):
        return NO_DATA + " ผมตอบได้เรื่องขา ขีดจำกัด วิธีใช้ และของที่กล้องเห็น", "check", []
    if re.search(BROKEN, question):
        kinds = parts.basics_asked(question)[0] or (["led"] if "ไฟไม่ติด" in question else [])
        return "\n".join(["ดูจากภาพบอกไม่ได้ว่าเสียหรือต่อผิด ลองเช็กตามนี้", "- ไฟเลี้ยงกับกราวด์ต่อครบไหม วัดด้วยมิเตอร์", "- สายหลวมหรือเสียบผิดแถวไหม"]
                         + [f"- {parts.BASIC[k]['name']}: {m}" for k in kinds[:3] for m in parts.BASIC[k]["mistakes"]]), "check", []
    if ask_code(seen) and re.search(r"กี่โอห์ม|โอห์มเท่า|ค่าเท่า|กี่เค|ค่าอะไร|อ่านค่า|รหัส", question) and not re.search(r"\d|แล็บ|ต้องใช้", question):
        return f"จากรหัสที่คุณบอก ตัวนี้ค่าเต็มคือ {told}" if told else ask_code(seen), "color", []
    if cap_kind(seen) and re.search(r"ค่าเท่า|ค่าอะไร|กี่(ไมโคร|ฟารัด|นาโน|โวล)|ความจุ|อ่านค่า", question) and not re.search(r"\d|แล็บ|ต้องใช้", question):
        return f"จากที่คุณบอก C ตัวนี้คือ {told}" if "F" in told else "ผมมองตัวหนังสือบน C ไม่ค่อยเห็นครับ " + ohm.ASK_CAP[cap_kind(seen)], "color", []
    if text := ohm.pot(question, bool(ask_code(seen))):     # รหัสบน R ปรับค่าได้
        return text[0], "color", []
    # ถามค่าของ R ที่อยู่หน้ากล้อง (ohm_seen = ค่าที่ตัวอ่านแถบสีมั่นใจแล้ว)
    if any(n == "Resistor" for n, state, c in seen) and not re.search(r"\d", question) and re.search(r"กี่โอห์ม|โอห์มเท่า|ค่าเท่า|กี่เค|ค่าอะไร|อ่านค่า", question) and not re.search(r"แล็บ|ต้องใช้", question):
        if told:
            return f"จากสีที่คุณบอก R ตัวนี้คือ {told}", "color", []
        if ohm_seen:
            return f"กล้องอ่านแถบสีได้ {ohm_seen}\nสีจากกล้องเพี้ยนได้ เทียบกับสีบนตัวจริงอีกที", "color", []
        return "ผมไม่มั่นใจเรื่องสีครับ ช่วยบอกสีเรียงจากซ้ายไปขวาหน่อยได้ไหม เช่น น้ำตาล ดำ แดง ทอง จะได้คิดค่าให้", "color", []
    if re.search(r"(กี่|มี.*)(แบบ|ชนิด|ประเภท)|(แบบ|ชนิด|ประเภท)(ไหน|อะไร)บ้าง", question) and not re.search(r"แล็บ|เห็น", question):
        for words, text in TYPES.items():
            if re.search(words, question, re.I):
                return text, "table", []
    if text := told_kind(question):
        return text, "color" if "สีเรียง" in text else "check", []
    have, unknown = parts.numbers_asked(question)
    first = ""
    if have and only_number(question):
        return "\n\n".join(parts.detail(n, "ทำอะไร ขา ขีดจำกัด บอร์ด") for n in have), "table", parts.sheets(have)
    # ถามต่อโดยไม่พูดเบอร์ เช่น "ขา 4 ล่ะ" ใช้เบอร์ที่เพิ่งคุยกัน (last)
    this_one = re.search(r"(ตัว|อัน)(นี้|นี่|เนี่ย)", question) and not ask_number(seen)
    if last in parts.TABLE and not have and not unknown and parts.topics(question) and not names_in(question) and not this_one \
            and not re.search(r"ขาด|ครบ|ต้องใช้|ต้องมี|แล็บ|เห็น|เจอ|วงจร|กี่ตัว|เบอร์", question):
        have = [last]
    if not have and not unknown and set(parts.topics(question)) & {"pins", "limits", "strong", "mistakes", "formula"}:
        have = [n for kind, n in USUAL.items() if SHORT[kind] in names_in(question)]
        first = "ถ้าเป็นรุ่นที่นิยม\n" if have and not re.search(r"เห็น|เจอ|มีกี่|กี่ตัว", question) else ""
        have = have if first else []
    # ของที่ไม่มีเบอร์ เช่น R ทุกแบบ LED รีเลย์ ตอบหัวข้อเดียวกับของที่มีเบอร์
    if not have and not unknown and not re.search(r"โอห์ม|ค่าเท่า|เห็น|เจอ|กี่(ตัว|ดวง|อัน)|ขาด|ครบ|ต้องใช้|ต้องมี|แล็บ", question):
        kinds, rest = parts.basics_asked(question)
        if not kinds and re.search(r"(ตัว|อัน)(นี้|นี่|เนี่ย)", question) and set(parts.topics(question)) - {"can"}:
            kinds, rest = [k for k, b in parts.BASIC.items() if {n for n, state, c in seen} & set(b["kinds"])], question
        both = {"bjt", "mosfet"} <= set(kinds)         # ถามเทียบกัน ให้ quick ตอบ
        if kinds and not both and (parts.topics(question) or only_number(rest)):
            return "\n\n".join(parts.basic(k, rest) for k in kinds[:3]), "table", []
    plain = first + "\n\n".join([parts.detail(n, question) for n in have] + [f"ไม่มีเบอร์ {w} ในตาราง จึงไม่รู้ข้อมูล" + parts.maybe(w) for w in unknown])
    # เรื่องขา ตัวเลข และเบอร์ที่ไม่มี ตอบจากตารางตรงๆ เพราะผิดแล้วของพังได้
    if unknown or (have and (parts.topics(question) or re.search(r"ต่อ|ดาต้า|datasheet", question, re.I))):
        return plain, "table", parts.sheets(have)
    if not have and (answer := quick(question, seen, lab, found, values, how)):
        return answer, "check", []
    facts = make_facts(question, seen, lab, found)
    if values:
        facts += "\nของที่ต้องใช้ในแล็บนี้: " + ", ".join(values)
    try:
        with one_question:
            answer = ask_ai(question, facts)
    except (OSError, ValueError, KeyError):
        return plain or summary(seen, lab, found), "off", parts.sheets(have)
    if re.search(r"ไม่มี(ข้อมูล|คำตอบ)|ไม่รู้|ไม่ทราบ|ไม่(ได้)?ระบุ", answer):       # AI บอกเองว่าไม่รู้ ตัดส่วนที่มันพูดต่อทิ้ง
        know = [f"{detector.THAI[n]}: {INFO[n]}" for n, short in SHORT.items() if n in INFO and short in names_in(question)]
        return NO_DATA + ("\n\n" + plain if plain else "") + ("\n\nที่รู้คือ\n" + "\n".join(know[:3]) if know and not plain else ""), "summary", parts.sheets(have)
    if is_safe(answer, facts, question, seen):
        return answer, "ai", parts.sheets(have)
    return plain or "เรื่องนี้ผมยังไม่มีข้อมูลที่มั่นใจ จึงไม่ขอเดา\n" + summary(seen, lab, found), "summary", parts.sheets(have)
