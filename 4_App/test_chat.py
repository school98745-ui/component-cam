"""ทดสอบตัวกันตอบมั่วของแชท ไม่ต้องเปิด AI   วิธีใช้: python test_chat.py"""
import re

import chat
import parts

SEEN = [("Arduino-Uno", "sure", 1), ("LED-Light", "unsure", 2)]
IC = [("IC-Chip", "sure", 1)]
LAB = {"Arduino-Uno": 1, "Breadboard": 1}
FOUND = {"Arduino-Uno": 1}


def safe(question, answer, seen=SEEN, lab=LAB):
    return chat.is_safe(answer, chat.make_facts(question, seen, lab, FOUND), question, seen)


tests = {
    "สรุปบอกของที่ขาดถูก": ("เบรดบอร์ด 1 ตัว" in chat.summary(SEEN, LAB, FOUND), True),
    "สรุปไม่บอกว่าขาดของที่มีแล้ว": ("ขาด: Arduino" in chat.summary(SEEN, LAB, FOUND), False),
    "สรุปแยกของที่ไม่แน่ใจ": ("ไม่แน่ใจ อาจเป็น: LED 2 ตัว" in chat.summary(SEEN, LAB, FOUND), True),
    "ไม่เห็นอะไรก็บอกตรงๆ": (chat.summary([], {}, {}), "ตอนนี้ยังไม่เห็นอุปกรณ์"),
    "OLED ไม่ใช่ LED": (chat.names_in("จอ OLED"), {"จอ OLED"}),
    "ซีเนอร์ไดโอดไม่ใช่ไดโอด": (chat.names_in("ซีเนอร์ไดโอด"), {"ซีเนอร์ไดโอด"}),
    "คำตอบถูก ใช้ได้": (safe("ขาดอะไร", "ยังขาดเบรดบอร์ด 1 ตัว"), True),
    "แต่งชื่อของเพิ่ม ไม่ใช้": (safe("ขาดอะไร", "ยังขาดเบรดบอร์ดและมอสเฟต"), False),
    "แต่งตัวเลข ไม่ใช้": (safe("LED ใช้ไฟเท่าไร", "LED ใช้ไฟ 20 มิลลิแอมป์"), False),
    "ไม่เห็นแต่บอกว่ามี ไม่ใช้": (safe("มีมอสเฟตไหม", "มีมอสเฟตครับ"), False),
    "ไม่เห็นและบอกว่าไม่มี ใช้ได้": (safe("มีมอสเฟตไหม", "ตอนนี้ไม่เห็นมอสเฟต"), True),
    "ตอบว่าง ไม่ใช้": (safe("ขาดอะไร", ""), False),
    "มีคำอธิบายครบทุกชนิด": (set(chat.INFO) == set(chat.detector.THAI), True),
}
chat.AI_URL = "http://127.0.0.1:9/ไม่มี".encode("ascii", "ignore").decode()
tests["AI ปิดอยู่ ยังได้สรุป"] = (chat.reply("ช่วยแนะนำหน่อย", SEEN, LAB, FOUND)[1], "off")
chat.ask_ai = lambda q, f: "มีมอสเฟต 5 ตัว"
tests["AI ตอบมั่ว ได้สรุปแทน"] = (chat.reply("ช่วยแนะนำหน่อย", SEEN, LAB, FOUND)[1], "summary")

HELD, UNSURE = [("Resistor", "sure", 1)], [("BJT-Transistor", "unsure", 1)]
tests.update({
    "R ไม่มั่นใจ ถามสี ไม่บอกค่า": ("ช่วยบอกสี" in chat.reply("กี่โอห์ม", HELD, {}, {})[0], True),
    "คุณบอกสีแล้ว ใช้ค่านั้น": ("1 kΩ" in chat.reply("กี่โอห์ม", HELD, {}, {}, told="1 kΩ ±5%")[0], True),
    "ตอบว่ามอสเฟต ขอเบอร์ต่อ": ("พิมพ์เบอร์" in chat.reply("มอสเฟต", UNSURE, {}, {})[0], True),
    "ตอบว่าไอซี ขอเบอร์ต่อ": ("พิมพ์เบอร์" in chat.reply("เป็นไอซีครับ", UNSURE, {}, {})[0], True),
    "ตอบว่า R ขอสีต่อ": ("บอกสี" in chat.reply("R", UNSURE, {}, {})[0], True),
    "ไม่มีเบอร์ ไม่เดา": ("ไม่เดา" in chat.reply("มองไม่เห็นเบอร์", IC, {}, {})[0], True),
    "บอกชนิดพร้อมเบอร์": (chat.reply("ทรานซิสเตอร์ เบอร์ BC547", UNSURE, {}, {})[1], "table"),
    "เบอร์ที่ไม่มี บอกว่าไม่รู้": ("ไม่รู้ข้อมูล" in chat.reply("XYZ123", IC, {}, {})[0], True),
    "บอกสี 2 สี ขอให้ครบ": ("ครบทุกแถบ" in chat.reply("แดง ดำ", HELD, {}, {})[0], True),
})

DIODE, CAN, FLAT = [("Diode", "sure", 1)], [("Capacitor-10mf", "sure", 1)], [("Low-Voltage-Ceramic-Capacitor", "sure", 1)]
tests.update({
    "เห็นไดโอด ถามเบอร์": ("พิมพ์เบอร์บนตัว" in chat.reply("เบอร์อะไร", DIODE, {}, {})[0], True),
    "ตอบว่าไดโอด ขอเบอร์ต่อ": ("พิมพ์เบอร์" in chat.reply("ไดโอด", UNSURE, {}, {})[0], True),
    "เห็นไดโอด พิมพ์เบอร์": (chat.reply("1N4007", DIODE, {}, {})[1], "table"),
    "C กระป๋อง ถามค่า ขอให้พิมพ์": ("1000uF 25V" in chat.reply("ค่าเท่าไหร่", CAN, {}, {})[0], True),
    "C เซรามิก ถามค่า ขอเลข": ("104" in chat.reply("ค่าเท่าไหร่", FLAT, {}, {})[0], True),
    "บอกค่า C แล้ว ใช้ค่านั้น": ("47 µF" in chat.reply("ค่าเท่าไหร่", CAN, {}, {}, told="47 µF 50 V")[0], True),
    "C มีกี่แบบ": ("แทนทาลัม" in chat.reply("ตัวเก็บประจุมีกี่แบบ", [], {}, {})[0], True),
    "ไดโอดมีกี่แบบ": ("1N4148" in chat.reply("ไดโอดมีแบบไหนบ้าง", [], {}, {})[0], True),
    "แทนทาลัม ขีดคือบวก": ("ขั้วบวก" in chat.reply("แทนทาลัมขาไหนบวก", [], {}, {})[0], True),
    "ทุกตัวที่ต้องอ่านตัวหนังสือ มีคำถาม": ([n for n in (*chat.HAS_NUMBER, *chat.HAS_CODE) if n not in chat.ASK], []),
})

# คนพิมพ์ไม่เหมือนกัน เว้นวรรคบ้าง ติดกันบ้าง ขีดผิดที่บ้าง
for text in ("น้ำตาลดำแดงทอง", "น้ำตาล-ดำ-แดง-ทอง", "น้ำตาล+ดำ+แดง+ทอง", "น้ำ ตาล ดำ แดงทอง", "น้ำตาล\nดำ\nแดง\nทอง", "น้ำตาลแล้วก็ดำแดงทอง", "brownblackredgold"):
    tests["สี " + repr(text)] = ("= 1 kΩ" in chat.reply(text, HELD, {}, {})[0], True)
wrong = []
for name in parts.TABLE:
    piece = re.findall(r"[A-Za-z]+|\d+", name)
    for text in (name.lower(), name.replace("-", ""), " ".join(piece), "-".join(piece), "_".join(piece), "".join(piece[:-1]) + " " + piece[-1]):
        if parts.numbers_asked(f"มอสเฟต {text} ครับ") != ([name], []):
            wrong.append(text)
tests["ทุกเบอร์ในตาราง พิมพ์ได้ 6 แบบ"] = (wrong, [])
for text in ("MF 200", "MF-200", "MF200"):
    tests[f"{text} ไม่มีในตาราง บอกว่าไม่รู้"] = (parts.numbers_asked(text), ([], ["MF200"]))
tests["FQP 30N06L ไม่มีในตาราง บอกว่าไม่รู้"] = (parts.numbers_asked("FQP 30N06L"), ([], ["FQP30N06L"]))
tests["ตัวเลขที่ไม่ใช่เบอร์ ไม่จับ"] = ([parts.numbers_asked(t) for t in ("LED 100 ดวง", "ตัวถัง TO-220", "ESP 32", "มี R 330 ไหม", "ใช้ไฟ 12 V")], [([], [])] * 5)

POT = [("Taper-Potentiometer", "sure", 1)]


def say(text, seen=(), **more):
    return chat.reply(text, list(seen), {}, {}, **more)[0]


tests.update({
    "R 3 ขา บอกหน้าที่ขากลาง": ("ขา 2 (กลาง): ขาปรับ" in say("r 3 ขา แต่ละขาทำหน้าที่อะไร"), True),
    "R 4 ขา เป็นแบบวัดกระแส": ("คู่วัด" in say("R 4 ขา ขาไหนทำอะไร"), True),
    "วอลลุ่ม 6 ขา เป็น 2 ตัว": ("ตัวที่ 2" in say("วอลลุ่ม 6 ขา ต่อยังไง"), True),
    "RGB 4 ขา ไม่ใช่ R 4 ขา": ("ขาร่วม" in say("rgb 4 ขา ต่อยังไง"), True),
    "LDR กับเทอร์มิสเตอร์ มีขีดจำกัด": (all("ขีดจำกัด\n- " in say(t) for t in ("ldr รับแรงดันได้เท่าไหร่", "เทอร์มิสเตอร์มีข้อจำกัดอะไร")), True),
    "ทรานซิสเตอร์ไม่บอกเบอร์ บอกหน้าที่ขา ไม่เดาค่า": ("B (เบส)" in (r := say("ทรานซิสเตอร์ขาไหนทำหน้าที่อะไร")) and "ขีดจำกัด" not in r, True),
    "มอสเฟตไม่บอกเบอร์ ขอเบอร์": ("พิมพ์เบอร์บนตัว" in say("มอสเฟตรับแรงดันได้เท่าไหร่"), True),
    "ถามใช้แทน ไม่ปนขีดจำกัด": ("ขีดจำกัด" in say("ใช้อะไรแทน BC547 ได้"), False),
    "ใช้กับ ESP32 ได้ไหม": ("ใช้กับบอร์ด" in say("IRF540N ใช้กับ esp32 ได้ไหม"), True),
    "เรื่องที่ไม่มี บอกว่าไม่มี": ("ไม่ขอเดา" in say("CD4066 สูตร"), True),
    "ถือวอลลุ่ม ถามค่า ขอรหัส": ("พิมพ์รหัสบนตัว" in say("ตัวนี้กี่โอห์ม", POT), True),
    "บอกว่าเป็นวอลลุ่ม ขอรหัส": ("พิมพ์รหัสบนตัว" in say("วอลลุ่ม", UNSURE), True),
    "มองรหัสไม่เห็น ไม่เดา": ("ไม่เดา" in say("ไม่เห็นเบอร์", POT), True),
})
for text, want in (("B10K", "10 kΩ"), ("b 10 k", "10 kΩ"), ("10KB", "10 kΩ"), ("A50K", "50 kΩ"), ("B1M", "1 MΩ"), ("103", "10 kΩ"), ("W103", "10 kΩ"), ("3296W-103", "10 kΩ"), ("502", "5 kΩ"), ("รหัส 104 ครับ", "100 kΩ"), ("10k", "10 kΩ"), ("500 โอห์ม", "500 Ω")):
    tests[f"รหัสบน R ปรับค่าได้ {text}"] = ((chat.ohm.pot(text, True) or ("", ""))[1], want)
tests["ไม่ได้ถือวอลลุ่ม เลขเปล่าไม่ใช่รหัส"] = ([chat.ohm.pot(t) for t in ("103", "ขา 103", "BC547", "ไฟ 12V", "555")], [None] * 5)
tests["ตัวเลขที่ไม่ใช่รหัส ไม่คิดเป็นค่า"] = ([chat.ohm.pot(t, True) for t in ("3 ขา", "ใช้ไฟ 5V ได้ไหม", "NE555", "BC547 คืออะไร")], [None] * 4)

fake = {"text": ""}
chat.ask_ai = lambda question, facts: fake["text"]      # แทน AI ด้วยคำตอบที่ตั้งไว้ เพื่อดูว่าตัวกันทำงาน


def with_ai(text, question, seen=()):
    fake["text"] = text
    return say(question, seen)


tests.update({
    "AI แต่งชื่อคน ไม่แสดง": ("McFadden" in with_ai("Arduino Uno ออกแบบโดย Paul McFadden", "ช่วยเล่าประวัติ Arduino Uno"), False),
    "AI บอกว่าไม่มีข้อมูล แล้วพูดต่อ ตัดทิ้ง": ("เสียงเพราะ" in with_ai("ไม่มีข้อมูล แต่บัซเซอร์เสียงเพราะ", "บัซเซอร์เพราะไหม"), False),
    "AI บอกว่าไม่มีข้อมูล บอกส่วนที่รู้": ("ที่รู้คือ" in with_ai("ไม่มีข้อมูล", "เบรดบอร์ดทำจากอะไร"), True),
    "AI พูดเหมือนแน่ใจ ทั้งที่ไม่แน่ใจ ไม่แสดง": (with_ai("เห็น LED 1 ตัวครับ", "ช่วยแนะนำของหน่อย", [("LED-Light", "unsure", 1)]).startswith("เห็น LED"), False),
    "AI บอกว่ามีของที่กล้องไม่เห็น ไม่แสดง": (with_ai("แล็บนี้มีเบรดบอร์ด 1 ตัว", "ช่วยเล่าให้เพื่อนฟังหน่อย", [("LED-Light", "sure", 1)]).startswith("แล็บนี้มี"), False),
    "สรุปที่เห็น ใช้ผลกล้องตรงๆ": (say("สรุปสิ่งที่เห็นหน่อย", SEEN) == chat.summary(SEEN, {}, {}), True),
    "ถามราคา ไม่เดา": (chat.NO_DATA in say("ราคา NE555 เท่าไหร่"), True),
    "ไฟไม่ติด ให้วิธีเช็ก ไม่ฟันธง": ("บอกไม่ได้" in say("ทำไมไฟไม่ติด"), True),
})

asked = parts.numbers_asked
tests.update({
    "NE555P คือ NE555": (asked("NE555P คืออะไร"), (["NE555"], [])),
    "555 เฉยๆ ก็รู้": (asked("ขา 555"), (["NE555"], [])),
    "7805 คือ LM7805": (asked("7805ใช้ทำอะไร"), (["LM7805"], [])),
    "7905 ไม่ใช่ 7805": (asked("7905"), (["LM7905"], [])),
    "74LS08 กับ 7408 เบอร์เดียวกัน": (asked("74LS08 7408"), (["74HC08"], [])),
    "BC549 ไม่มี ห้ามเดาเป็น BC547": (asked("BC549 คืออะไร"), ([], ["BC549"])),
    "220 โอห์มไม่ใช่เบอร์": (asked("R 220 โอห์ม"), ([], [])),
    "ESP32 ไม่ใช่เบอร์ในตาราง": (asked("ESP32 ใช้ทำอะไร"), ([], [])),
    "ขาของ 7805 ถูก": (list(parts.TABLE["LM7805"]["pins"].values()), ["VI", "GND", "VO"]),
    "ถามขา ไม่ผ่าน AI": (chat.reply("NE555 ขาไหนไฟเลี้ยง", [], {}, {})[1], "table"),
    "ขาไฟเลี้ยง 555 คือขา 8": ("ขา 8: VCC" in chat.reply("NE555 ขา 8 คืออะไร", [], {}, {})[0], True),
    "ถามขาเดียว ได้ขาเดียว": ("ขา 4: RESET" in (r := chat.reply("ขา 4 ของ NE555 ทำหน้าที่อะไร", [], {}, {})[0]) and "THRES" not in r, True),
    "ถามแต่ละขา ได้ครบ 8 ขา": (all(f"\n{i}: " in chat.reply("NE555 แต่ละขาทำหน้าที่อะไร", [], {}, {})[0] for i in range(1, 9)), True),
    "พิมพ์ NE55 ก็รู้ว่า NE555": (asked("NE55 ทำอะไรได้บ้าง"), (["NE555"], [])),
    "7805 จ่ายได้เท่าไหร่": ("1A" in chat.reply("7805 จ่ายกระแสได้เท่าไหร่", [], {}, {})[0], True),
    "ระยะอัลตราโซนิก": ("400 cm" in chat.reply("เซนเซอร์อัลตราโซนิกวัดได้ไกลเท่าไหร่", [], {}, {})[0], True),
    "ถามจำนวนที่เห็น ไม่ใช่ถามสเปก": ("400" in chat.reply("เห็นเซนเซอร์อัลตราโซนิกกี่ตัว", [], {}, {})[0], False),
    "ทุกเบอร์มีสรุปครบ": ([n for n in parts.TABLE if n not in parts.NOTES], []),
    "ทุกเบอร์และของที่ไม่มีเบอร์ มีหัวข้อครบเหมือนกัน": ([k for k, note in [*parts.NOTES.items(), *parts.BASIC.items()] if not all(note.get(t) for t in ("can", "pins", "limits", "board", "similar", "mistakes", "ref"))], []),
    "ของที่ไม่มีเบอร์ ชื่อชนิดตรงกับกล้อง": ([n for b in parts.BASIC.values() for n in b["kinds"] if n not in chat.detector.THAI], []),
    "ขาในบันทึกตรงกับตาราง": ([n for n in parts.NOTES if set(parts.NOTES[n]["pins"]) != set(parts.TABLE[n]["pins"])], []),
    "ของครบยัง": (chat.reply("ของครบยัง", SEEN, LAB, FOUND)[0], "แล็บนี้ยังขาด: เบรดบอร์ด 1 ตัว"),
    "ยังไม่เลือกแล็บ ก็บอกตรงๆ": ("ยังไม่ได้เลือกแล็บ" in chat.reply("ขาดอะไรบ้าง", SEEN, {}, {})[0], True),
    "มีมอสเฟตไหม": (chat.reply("มีมอสเฟตรึเปล่า", SEEN, LAB, FOUND)[0], "ตอนนี้ไม่เห็นมอสเฟต"),
    "LED ที่ไม่แน่ใจ ไม่นับเป็นเห็น": ("ยังไม่แน่ใจ" in chat.reply("LED มีกี่ตัว", SEEN, LAB, FOUND)[0], True),
    "ถามโอห์ม บอกว่าอ่านไม่ได้": ("อ่านค่าบนตัวอุปกรณ์ไม่ได้" in chat.reply("ตัวต้านทานกี่โอห์ม", SEEN, LAB, FOUND)[0], True),
    "AI แต่งเลขขา ไม่ใช้": (safe("แนะนำ LED หน่อย", "LED ต่อขั้วบวกที่ขา 1"), False),
    "LED ต่อยังไง ไม่ผ่าน AI": ("ตัวต้านทานต่ออนุกรม" in chat.reply("LED ต่อยังไง", SEEN, LAB, FOUND)[0], True),
    "ต่อของที่ไม่มีข้อมูล ไม่เดา": ("ไม่ขอเดา" in chat.reply("คีย์แพดต่อยังไง", SEEN, LAB, FOUND)[0], True),
    "ถามแบบถ้า ไม่ใช่ถามว่าเห็นไหม": (chat.quick("ถ้าไม่มีตัวต้านทานจะเป็นอะไรไหม", SEEN, LAB, FOUND, [], ""), None),
    "ของที่ต้องใช้มี LED ด้วย": ("LED 1 ตัว" in chat.reply("แล็บนี้ต้องใช้อะไรบ้าง", [], {"LED-Light": 1}, {}, ["ไอซี NE555"])[0], True),
    "ตัวนี้ใช้ทำอะไร หมายถึงของหน้ากล้อง": (chat.INFO["Arduino-Uno"] in chat.reply("ตัวนี้ใช้ทำอะไร", SEEN, LAB, FOUND)[0], True),
    "ตัวนี้ ตอนไม่เห็นอะไร": (chat.reply("ตัวนี้คืออะไร", [], {}, {})[0], "ตอนนี้กล้องยังไม่เห็นอุปกรณ์"),
    "เบอร์ไม่มี บอกว่าไม่รู้": ("ไม่มีเบอร์ XR2206" in chat.reply("XR2206 คืออะไร", [], {}, {})[0], True),
    "เห็นไอซีแต่ไม่รู้เบอร์ ขอให้พิมพ์": ("ช่วยพิมพ์เบอร์" in chat.reply("ตัวนี้คืออะไร", IC, {}, {})[0], True),
    "ถามว่าเบอร์อะไร ไม่เดา": (chat.reply("ไอซีตัวนี้เบอร์อะไร", IC, {}, {})[0], chat.ask_number(IC)),
    "ไม่ได้เห็นไอซี ไม่ต้องขอเบอร์": (chat.ask_number(SEEN), ""),
    "พิมพ์แค่เบอร์ ได้ขากับขีดจำกัด": ("ขา\n1: " in (r := chat.reply("เบอร์ 555 ครับ", IC, {}, {}))[0] and "ขีดจำกัด" in r[0] and r[1], "table"),
    "พิมพ์เบอร์ที่ไม่มี บอกว่าไม่รู้": ("ไม่มีเบอร์ XR2206" in chat.reply("XR2206", IC, {}, {})[0], True),
    "ถามต่อ ใช้เบอร์ล่าสุด": ("ขา 4: RESET" in chat.reply("ขา 4 ล่ะ", IC, {}, {}, last="NE555")[0], True),
    "ขาดอะไรบ้าง ไม่ใช่ถามขา": ("ยังขาด" in chat.reply("ขาดอะไรบ้าง", SEEN, LAB, FOUND, last="NE555")[0], True),
    "ตัวนี้ ที่ไม่ใช่ไอซี ไม่ใช้เบอร์เก่า": ("NE555" in chat.reply("ตัวนี้ใช้ทำอะไร", SEEN, LAB, FOUND, last="NE555")[0], False),
    "AI แต่งเบอร์เพิ่ม ได้ตารางแทน": (chat.reply("เล่าเรื่อง 7805 หน่อย", [], {}, {})[1], "summary"),
})

bad = 0
for name, (got, want) in tests.items():
    print("ผ่าน " if got == want else "ไม่ผ่าน", name, "" if got == want else f"ได้ {got} ต้องเป็น {want}")
    bad += got != want
print(f"ผ่าน {len(tests) - bad}/{len(tests)}")
raise SystemExit(bad > 0)
