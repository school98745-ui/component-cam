"""
ค้นข้อมูลจากเบอร์อุปกรณ์ในตาราง parts_table.json (ใช้กับแชท และกับตัวอ่านเบอร์ IC วันหลัง)
"""
import json
import re

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

TABLE_FILE = "parts_table.json"
NOTES_FILE = "parts_notes.json"             # หน้าที่ขา ขีดจำกัด จุดเด่น สรุปจากดาต้าชีตทีละเบอร์
BASIC_FILE = "basic_parts.json"             # ของที่ไม่มีเบอร์ เช่น R ทุกแบบ LED รีเลย์ จัดหัวข้อเหมือนกัน
PAGES_FILE = "limit_pages.json"             # ตารางขีดจำกัดอยู่หน้าไหนของดาต้าชีต
SHEETS = "D:/deep pro/Datasheets/pdf"      # โฟลเดอร์ดาต้าชีต

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

with open(TABLE_FILE, encoding="utf-8") as f:
    TABLE = json.load(f)
with open(NOTES_FILE, encoding="utf-8") as f:
    NOTES = json.load(f)
with open(BASIC_FILE, encoding="utf-8") as f:
    BASIC = json.load(f)
with open(PAGES_FILE, encoding="utf-8") as f:
    PAGES = json.load(f)

# ถามเรื่องไหน ตอบหัวข้อนั้น
TOPICS = {
    "pins": r"ขา(?!ด(?![ำ้])|ว|ย(?!าว))|pin|ต่อยังไง|ต่อไง",
    "limits": r"ขีดจำกัด|ข้อจำกัด|เงื่อนไข|ห้าม|เกิน|รับ|จ่าย|ส่งออก|(?<!แ)ทน|แรงดัน|โวล|แอมป์|กระแส|กำลัง|วัตต์|ไฟเลี้ยง|ระยะ|ไกล|เท่าไ|กี่(?!\s*(ตัว|ขา))",
    "strong": r"จุดเด่น|ข้อดี|ดียังไง",
    "can": r"ทำอะไร|คืออะไร|ใช้ทำ|ทำไรได้",
    "mistakes": r"พลาด|ระวัง|ผิดบ่อย|ไม่ทำงาน",
    "formula": r"สูตร|คำนวณ|ความถี่",
    "board": r"(?<!เบรด)บอร์ด|esp\s*-?32|arduino|อาดุย|อาร์ดุย|3\.3|ไมโครคอน",
    "similar": r"คล้าย|ต่างกัน|ต่างจาก|แทน",
}
TITLES = {"can": "ทำอะไรได้", "pins": "ขา", "limits": "ขีดจำกัด", "strong": "จุดเด่น", "board": "ใช้กับบอร์ด",
          "similar": "ตัวที่คล้ายกันหรือใช้แทน", "mistakes": "จุดที่พลาดบ่อย", "formula": "สูตร"}


def clean(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def make_names():
    """ชื่อเรียกหลายแบบของเบอร์เดียวกัน เช่น 555 = NE555, 7805 = LM7805, 7408 = 74LS08 = 74HC08"""
    names = {clean(n): n for n in TABLE}
    for n in TABLE:
        key = clean(n)
        extra = []
        if m := re.fullmatch(r"74(HC|LS)(\d+)", key):
            extra = [f"74{kind}{m[2]}" for kind in ("", "HC", "HCT", "LS")] + [f"SN74{kind}{m[2]}" for kind in ("HC", "LS")]
        elif m := re.fullmatch(r"CD(4\d+)", key):
            extra = [m[1], f"HEF{m[1]}"]
        elif m := re.fullmatch(r"LM(7[89]\d\d)", key):
            extra = [m[1], "L" + m[1], "KA" + m[1]]
        elif m := re.fullmatch(r"NE(55[56])", key):
            extra = [m[1], "LM" + m[1]] + (["NE55", "E55"] if m[1] == "555" else [])    # พูดหรือพิมพ์ตก
        elif key.startswith("HCSR"):
            extra = [key[2:]]
        elif key in ("LM741", "LM386", "LM324", "LM358", "LM317", "LM35"):
            extra = [key[2:]] if key != "LM35" else []
        for e in extra:
            names.setdefault(e, n)
    names.setdefault("UA741", "LM741")
    return names


NAMES = make_names()


def lookup(word):
    """หาเบอร์ ยอมให้มีตัวอักษรต่อท้าย เช่น NE555P, LM358N แต่ไม่ยอมให้ตัวเลขต่าง"""
    key = clean(word)
    if key in NAMES:
        return NAMES[key]
    short = re.sub(r"(?<=\d)[A-Z]{1,3}$", "", key)
    if short in NAMES:
        return NAMES[short]
    more = [n for k, n in NAMES.items() if re.fullmatch(re.escape(key) + r"[A-Z]{1,2}", k)]
    return more[0] if len(set(more)) == 1 and len(key) >= 5 else None


# คำอังกฤษที่ตามด้วยเลขได้ แต่ไม่ใช่เบอร์ เช่น LED 100 ดวง, ตัวถัง TO-220
NOT_NUMBER = "LED|ESP|UNO|MEGA|NANO|LAB|PIN|VCC|AC|DC|USB|RGB|LDR|OHM|IC|MOSFET|PWM|NPN|PNP|TO|SOT|DIP|SOP|HZ|KHZ|VOLT|AMP|PF|NF|UF|MA|MV|CAP|DIODE|RELAY|SERVO|AND|OR|SMD|ADC|DAC|MCU|PCB|EP|NO"
GAP = r"[\s_\-–—]{1,3}"


def join_name(question):
    """เบอร์ที่พิมพ์เว้นวรรคหรือขีดไม่ตรงชื่อจริง ต่อให้เป็นคำเดียว เช่น IRFZ 44 N = IRFZ44N, MF 200 = MF200"""
    words = list(re.finditer(r"[A-Za-z0-9.]+", question))
    result, end, i = "", 0, 0
    while i < len(words):
        many = 1
        for n in (4, 3, 2):         # ลองต่อคำยาวที่สุดก่อน
            some = words[i:i + n]
            if len(some) < n or not all(re.fullmatch(GAP, question[a.end():b.start()]) for a, b in zip(some, some[1:])):
                continue
            name = "".join(w[0] for w in some)
            if re.search(r"[A-Za-z]", name) and (clean(name) in NAMES or re.search(r"\d", some[-1][0]) and not re.search(r"\d{2}", some[0][0]) and lookup(name)):
                many = n
                break
        first, last = words[i], words[i + many - 1]
        word = lookup("".join(w[0] for w in words[i:i + many])) if many > 1 else first[0]
        result, end, i = result + question[end:first.start()] + word, last.end(), i + many
    result += question[end:]
    # เบอร์ที่ไม่มีในตาราง ต่อให้ด้วย จะได้บอกได้ว่าไม่รู้จัก
    return re.sub(rf"(?<![A-Za-z0-9])(?!(?:{NOT_NUMBER})[\s_\-–—])([123][A-Z]{{1,2}}|[A-Z]{{2,5}}){GAP}(\d{{3,}}[A-Z]{{0,3}}|\d{{2,}}[A-Z]\d+[A-Z]?)(?![A-Za-z0-9.]|\s*(?:v|ma|k|ohm|โอห์?ม|โวล|ตัว|ดวง|บาท|มิลลิ))", r"\1\2", result, flags=re.I)


def numbers_asked(question):
    """คืน (เบอร์ที่มีในตาราง, เบอร์ที่ไม่มี) จากคำถาม"""
    have, unknown = [], []
    question = join_name(question)
    question = re.sub(r"(?<=\d)[oO](?=\d)", "0", question)       # 78o5 พิมพ์ตัวโอแทนศูนย์
    for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*[A-Za-z0-9]", question):
        if not re.search(r"\d{2}", word):
            continue
        hit = lookup(word)
        if re.fullmatch(r"\d+", word) and not re.search(r"เบอร์|ไอซี|ic|ขา|ดาต้า", question, re.I) and word not in ("555", "741"):
            hit = None if len(word) < 4 else hit      # เลขเปล่าสั้นๆ เช่น 220 อาจเป็นค่าโอห์ม
        if hit:
            have.append(hit)
        elif re.fullmatch(r"(?=.*[A-Za-z])[A-Za-z0-9]*\d{3,}[A-Za-z0-9.\-]*|[A-Za-z]{2,5}\d{2,}[A-Za-z]\d+[A-Za-z]?", word):
            unknown.append(word)
    return list(dict.fromkeys(have)), list(dict.fromkeys(unknown))


def maybe(word):
    """เบอร์ที่น่าจะพิมพ์เกินหรือตกไป 1 ตัว ถามกลับ ไม่ตอบแทน  เลขที่ต่างกันเช่น BC549 กับ BC547 ไม่ถาม เพราะเป็นคนละเบอร์"""
    key = clean(word)
    near = {n for c, n in NAMES.items() if len(c) >= 4 and (len(key) == len(c) + 1 and any(key[:i] + key[i + 1:] == c for i in range(len(key)))
                                         or len(key) == len(c) - 1 and any(c[:i] + c[i + 1:] == key for i in range(len(c))))}
    return f" หมายถึง {' หรือ '.join(sorted(near))} หรือเปล่า พิมพ์เบอร์มาอีกทีได้เลย" if 0 < len(near) <= 3 else ""


def topics(question):
    """คำถามนี้ถามเรื่องอะไรบ้าง"""
    found = [t for t in TITLES if re.search(TOPICS[t], question, re.I)]
    # "ข้อจำกัดคืออะไร" "แต่ละขาทำอะไร" ไม่ได้ถามว่าใช้ทำอะไร
    return found if found == ["can"] or re.search(r"ใช้ทำ|ทำอะไรได้|ทำไรได้", question) else [t for t in found if t != "can"]


def write(title, note, question):
    """เรียงคำตอบแบบเดียวกันทุกอุปกรณ์ ถามเรื่องไหนตอบเรื่องนั้น ไม่ได้บอกเรื่องตอบครบทุกหัวข้อ"""
    want = topics(question)
    lines = [title]
    for t in want or TITLES:
        some = note.get(t)
        if not some and want:
            lines += ["", TITLES[t], "- ไม่มีข้อมูลเรื่องนี้ จึงไม่ขอเดา"]
        elif some:
            some = [f"{p}: {text}" for p, text in some.items()] if t == "pins" else ["- " + x for x in ([some] if isinstance(some, str) else some)]
            lines += ["", TITLES[t]] + some
    return "\n".join(lines) + f"\n\nสรุปจาก {note['ref']}"


def detail(name, question):
    """ตอบเรื่องขา ขีดจำกัด จุดเด่น จากที่สรุปไว้ ไม่ผ่าน AI เพราะตัวเลขผิดแล้วของพังได้"""
    note = NOTES[name]
    asked = [p for p in re.findall(r"ขา(?:ที่)?\s*(\d+)", question) if p in note["pins"]]
    if asked:
        return "\n".join([name] + [f"ขา {p}: {note['pins'][p]}" for p in asked]) + f"\n\nสรุปจาก {note['ref']}"
    text = write(f"{name}: {TABLE[name]['use']}", note, question)
    if TABLE[name]["group"] in ("ทรานซิสเตอร์", "ไทริสเตอร์") and "\nขา\n" in text:
        text += "\nลำดับขาอาจต่างกันตามผู้ผลิต เช็กดาต้าชีตของยี่ห้อที่ใช้ก่อนต่อ"
    return text


def basics_asked(question):
    """ของที่ไม่มีเบอร์ในคำถาม เช่น R 3 ขา วอลลุ่ม LED ดูชื่อเฉพาะก่อนชื่อกว้าง คืน (ชื่อที่เจอ, คำที่เหลือ)"""
    found, rest = [], question
    for key, b in BASIC.items():
        rest, count = re.subn(b["words"], " ", rest, flags=re.I)
        found += [key] if count else []
    return found, rest


def basic(key, question):
    return write(f"{BASIC[key]['name']}: {BASIC[key]['use']}", BASIC[key], question)


def sheets(names):
    """ดาต้าชีตที่เปิดได้ในเครื่อง [ชื่อเบอร์, ชื่อไฟล์, หน้าที่มีขีดจำกัด]"""
    return [[n, TABLE[n]["file"], PAGES.get(TABLE[n]["file"], 1)] for n in names if TABLE[n].get("file")]


FILES = {p.get("file") for p in TABLE.values()} - {"", None}
