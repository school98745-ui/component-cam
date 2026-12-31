"""
แปลงแถบสีของตัวต้านทานเป็นค่าโอห์ม ใช้ตารางสีกับสูตรล้วน ไม่ใช้ AI จึงไม่มีการเดา
ใช้ทั้งกับแชท (คนพิมพ์สีมา) และกับตัวอ่านแถบสีจากกล้อง
"""
import itertools
import re

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

# สี: (ชื่อไทย, ตัวเลข, ตัวคูณ, ความคลาดเคลื่อน %)
COLORS = {
    "black": ("ดำ", 0, 1, None), "brown": ("น้ำตาล", 1, 10, 1), "red": ("แดง", 2, 100, 2), "orange": ("ส้ม", 3, 1e3, None),
    "yellow": ("เหลือง", 4, 1e4, None), "green": ("เขียว", 5, 1e5, 0.5), "blue": ("น้ำเงิน", 6, 1e6, 0.25), "violet": ("ม่วง", 7, 1e7, 0.1),
    "grey": ("เทา", 8, 1e8, 0.05), "white": ("ขาว", 9, 1e9, None), "gold": ("ทอง", None, 0.1, 5), "silver": ("เงิน", None, 0.01, 10),
}
WORDS = {"น้ำเงิน": "blue", "นำเงิน": "blue", "น้ําเงิน": "blue", "ฟ้า": "blue", "น้ำตาล": "brown", "นำตาล": "brown", "น้ําตาล": "brown", "น้ำตาน": "brown",
         "ดำ": "black", "ดํา": "black", "แดง": "red", "ส้ม": "orange", "เหลือง": "yellow", "เขียว": "green", "ม่วง": "violet", "เทา": "grey", "ขาว": "white",
         "ทอง": "gold", "เงิน": "silver"}
# ค่าที่โรงงานผลิตขายจริง ใช้จับว่าอ่านสีผิดหรืออ่านกลับด้านไหม
E24 = [10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43, 47, 51, 56, 62, 68, 75, 82, 91]
# กล้องอ่าน: แถบสุดท้ายเป็นสีไหนได้บ้าง และเจอบ่อยแค่ไหน
LAST_4 = {"gold": 1, "silver": 0.3}
LAST_5 = {"brown": 1, "red": 0.3, "gold": 0.2, "green": 0.1}
RARE = 0.4          # ค่าที่ไม่ใช่ค่ายอดนิยม ถูกลดคะแนนเหลือเท่านี้
LEAD = 3            # ค่าที่ดีที่สุดต้องนำอันถัดไปกี่เท่า ถึงจะตอบค่าเดียว
LOWEST = 0.25       # คะแนนรวมต่ำกว่านี้ ไม่ตอบ
# LED แต่ละสีกินแรงดันประมาณกี่โวลต์ (ค่าทั่วไป รุ่นจริงดูดาต้าชีต) และกระแสที่ใช้คิด
LED_VOLT = {"red": 2.0, "orange": 2.0, "yellow": 2.1, "green": 3.0, "blue": 3.0, "white": 3.0}
LED_MA = 10
E96 = [round(100 * 10 ** (i / 96)) for i in range(96)]

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def show(ohm):
    """1000 เป็น 1 kΩ"""
    for size, unit in ((1e9, "GΩ"), (1e6, "MΩ"), (1e3, "kΩ")):
        if ohm >= size:
            return f"{ohm / size:.4g} {unit}"
    return f"{ohm:.4g} Ω"


def thai(colors):
    return " ".join(COLORS[c][0] for c in colors)


def value(colors):
    """อ่านจากซ้ายไปขวา คืน (โอห์ม, คลาดเคลื่อน %) อ่านไม่ได้คืน None  3 แถบ = ไม่มีแถบคลาดเคลื่อน (20%)"""
    if len(colors) not in (3, 4, 5, 6):
        return None
    count = 2 if len(colors) < 5 else 3
    digits = [COLORS[c][1] for c in colors[:count]]
    if None in digits:
        return None
    last = COLORS[colors[count + 1]][3] if len(colors) > count + 1 else 20
    if last is None:
        return None
    return round(int("".join(map(str, digits))) * COLORS[colors[count]][2], 4), last


def is_made(colors):
    """เป็นค่าที่มีขายจริงไหม"""
    count = 2 if len(colors) < 5 else 3
    digits = int("".join(str(COLORS[c][1]) for c in colors[:count]))
    return digits in E24 if count == 2 else digits in E96 or digits % 10 == 0 and digits // 10 in E24


def from_camera(bands):
    """bands = แถบเรียงซ้ายไปขวา แต่ละแถบคือ {สี: คะแนน} เพราะแสงทำให้สีเพี้ยน เช่น ทองดูเหมือนน้ำตาล
    ลองทุกสีที่เป็นไปได้ ทั้งสองด้าน เอาเฉพาะค่าที่มีขายจริง แล้วดูว่าค่าไหนคะแนนนำชัด
    คืน [(สีเรียงแล้ว, โอห์ม, %)] 1 ค่า = ชัด, 2 ค่า = สูสีกัน, ว่าง = อ่านไม่ได้"""
    if len(bands) not in (4, 5):
        return []
    last_ok = LAST_4 if len(bands) == 4 else LAST_5
    best = {}
    for side in (bands, bands[::-1]):
        for colors in itertools.product(*side):
            if colors[0] in ("black", "gold", "silver") or colors[-1] not in last_ok:
                continue
            got = value(colors)
            if not got or not is_made(colors) or not 0.1 <= got[0] <= 22e6:
                continue
            score = last_ok[colors[-1]]
            for band, color in zip(side, colors):
                score *= band[color] / max(band.values())
            if len(bands) == 5 and (COLORS[colors[2]][1] != 0 or COLORS[colors[0]][1] * 10 + COLORS[colors[1]][1] not in E24):
                score *= RARE
            if score > best.get(got[0], (0,))[0]:
                best[got[0]] = (score, colors, got[1])
    order = sorted(((score, colors, o, p) for o, (score, colors, p) in best.items()), reverse=True)
    order = [r for r in order if r[0] >= LOWEST]
    for many in (1, 2):
        if len(order) == many or len(order) > many and order[many - 1][0] >= LEAD * order[many][0]:
            return [r[1:] for r in order[:many]]
    return []


def colors_in(text):
    """หาชื่อสีในข้อความตามลำดับที่พิมพ์"""
    pattern = "|".join(sorted(WORDS, key=len, reverse=True))
    return [WORDS[w] for w in re.findall(pattern, text)]


def bands_for(ohm):
    """ค่านี้ต้องเป็นสีอะไร คืนสีแบบ 4 แถบ (5%) และ 5 แถบ (1%)"""
    by_digit = {d: c for c, (_, d, _, _) in COLORS.items() if d is not None}
    by_times = {m: c for c, (_, _, m, _) in COLORS.items()}
    result = []
    for count, last in ((2, "gold"), (3, "brown")):
        for times in sorted(by_times):
            digits = ohm / times
            if 10 ** (count - 1) <= round(digits, 6) < 10 ** count and abs(digits - round(digits)) < 1e-6:
                result.append([by_digit[int(d)] for d in str(round(digits))] + [by_times[times], last])
    return result


def led(question):
    """LED ต้องใช้ R กี่โอห์ม จาก R = (ไฟเลี้ยง - ไฟ LED) / กระแส"""
    volt = re.search(r"(\d+(?:\.\d+)?)\s*(?:v\b|โวล)", question, re.I)
    if not re.search(r"led|หลอดไฟ|แอลอีดี", question, re.I) or not re.search(r"(?<![a-z])r(?![a-z])|ต้านทาน|โอห์?ม", question, re.I) or not volt:
        return None
    color = next((c for c in colors_in(question) if c in LED_VOLT), None)
    supply, use = float(volt[1]), LED_VOLT[color or "red"]
    if supply <= use:
        return f"ไฟ {supply:g}V ไม่พอสำหรับ LED ดวงนี้ ซึ่งต้องใช้ประมาณ {use:g}V"
    need = (supply - use) / LED_MA * 1000
    size = 10 ** (len(str(int(need))) - 2)
    pick = next(v * size for v in E24 + [100] if v * size >= need - 1e-6)
    name = f"LED สี{COLORS[color][0]}" if color else "LED สีแดง (ไม่ได้บอกสี ขอคิดเป็นสีแดง)"
    return (f"ใช้ R ประมาณ {show(pick)} ต่ออนุกรมกับ {name}\nคิดจาก ({supply:g}V - {use:g}V) / {LED_MA} mA = {show(need)} แล้วเลือกค่าที่มีขายซึ่งไม่ต่ำกว่านี้"
            f"\nแถบสี: {thai(bands_for(pick)[0])}\nแรงดันของ LED เป็นค่าประมาณ รุ่นจริงดูดาต้าชีต")


def cap(question):
    """ตัวเลขบนตัวเก็บประจุ เช่น 104 = 10 ตามด้วยศูนย์ 4 ตัว หน่วย pF"""
    if not re.search(r"ตัวเก็บประจุ|คาปา|เซรามิก|(?<![a-z])c(?![a-z])|ฟารัด", question, re.I):
        return None
    m = re.search(r"(?<![\d.])(\d\d)(\d)([JKMZ])?(?![\d.]|\s*(?:[unpµ]|ไมโคร|นาโน|พิโก|v|โวล))", question, re.I)
    if not m or m[2] in "789" or m[1][0] == "0":
        return None
    pf = int(m[1]) * 10 ** int(m[2])
    more = {"J": " คลาดเคลื่อน ±5%", "K": " คลาดเคลื่อน ±10%", "M": " คลาดเคลื่อน ±20%", "Z": " คลาดเคลื่อน +80/-20%"}.get((m[3] or "").upper(), "")
    units = f"{pf:,} pF" + (f" = {pf / 1e3:g} nF" if pf >= 1000 else "") + (f" = {pf / 1e6:g} µF" if pf >= 10000 else "")
    return f"ตัวเก็บประจุ {m[1]}{m[2]}{m[3] or ''} = {units}{more}\nอ่านจาก {m[1]} ตามด้วยศูนย์ {m[2]} ตัว หน่วยเป็น pF"


ASK_CAP = {"can": "ช่วยพิมพ์ค่าบนตัวมาหน่อยได้ไหม เช่น 1000uF 25V",
           "flat": "ช่วยพิมพ์เลขบนตัวมาหน่อยได้ไหม เช่น 104 จะได้คิดเป็นความจุให้",
           "": "ช่วยพิมพ์ตัวหนังสือบนตัวมาหน่อยได้ไหม แบบกระป๋องเช่น 1000uF 25V แบบแบนเช่น 104"}
SIZE = {"u": 1e6, "µ": 1e6, "μ": 1e6, "m": 1e6, "ไ": 1e6, "n": 1e3, "น": 1e3, "p": 1, "พ": 1}        # ตัวแรกของหน่วย -> กี่ pF


def farad(pf):
    """1000000 pF เป็น 1 µF"""
    return f"{pf / 1e6:.6g} µF" if pf >= 1e6 else f"{pf / 1e3:.6g} nF" if pf >= 1e3 else f"{pf:.6g} pF"


def cap_mark(text, kind):
    """ตัวหนังสือบนตัวเก็บประจุ คืน (pF หรือ None, โวลต์ หรือ None, % , ข้อความที่เหลือ)  เลขเปล่าบนกระป๋องไม่เดาหน่วย"""
    volt = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:v(?![a-z])|โวล(?:ต์|ท์|ต|ท)?)", text, re.I)
    text = text.replace(volt[0], " ", 1) if volt else text
    pf, more = None, ""
    if m := re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mfd|[uµμnp]f?|ไมโคร|นาโน|พิโก)(?![a-z])\s*(?:ฟารัด)?", text, re.I):
        pf = float(m[1]) * SIZE[m[2][0].lower()]
    elif kind != "can" and (m := re.search(r"(?<![\w.])(\d\d)([0-6])([JKMZ])?(?![\w.])", text, re.I)) and (kind == "flat" or m[2] != "0"):
        pf = int(m[1]) * 10 ** int(m[2])
        more = {"J": " ±5%", "K": " ±10%", "M": " ±20%", "Z": " +80/-20%"}.get((m[3] or "").upper(), "")
    elif kind == "flat" and (m := re.search(r"(?<![\w.])(\d{1,2})(?![\w.])", text)):
        pf = int(m[1])          # เซรามิกเลข 1-2 ตัว คือ pF ตรงๆ
    return pf or None, float(volt[1]) if volt else None, more, text.replace(m[0], " ", 1) if pf else text


POT = r"ปรับ(ค่า|ได้)|ทริม|วอลลุ่ม|วอลุ่ม|โวล?ลุ่ม|โพเทน|พอต|potentiometer|trimmer|trimpot|(?<![a-z])pot(?![a-z])|เกือกม้า|3296|3362|rm-?065"


def pot(question, holding=False):
    """รหัสบน R ปรับค่าได้ เช่น B10K, 103, W103 คืน (คำตอบ, ค่า) ไม่ใช่เรื่องนี้คืน None  holding = กำลังถือ R ปรับค่าได้อยู่"""
    about = holding or re.search(POT, question, re.I)
    text = re.sub(r"(3296|3362|rm-?065)[a-z]?(?=\W)", " ", question + " ", flags=re.I)     # ชื่อรุ่น ไม่ใช่ค่า
    if about and re.search(r"(?<![a-z\d.])\d+(\.\d+)?\s*(v|โวล|ma|มิลลิ|w\b|วัตต์|ขา|รอบ|องศา|ตัว)", text, re.I):
        return None
    letter = size = None
    if m := re.search(r"(?<![a-z0-9.])([abc])\s?-?(\d+(?:\.\d+)?)\s?([km])(?![a-z0-9])", text, re.I):
        letter, size, code = m[1].upper(), float(m[2]) * {"k": 1e3, "m": 1e6}[m[3].lower()], (m[1] + m[2] + m[3]).upper()
    elif m := re.search(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s?([km])\s?([abc])(?![a-z0-9])", text, re.I):
        letter, size, code = m[3].upper(), float(m[1]) * {"k": 1e3, "m": 1e6}[m[2].lower()], (m[1] + m[2] + m[3]).upper()
    elif about and (m := re.search(r"(?<![a-z0-9.])([abcw]?)-?([1-9]\d)([0-6])(?![a-z0-9.]|\s*(?:k|m|โอห์?ม|ohm|Ω|กิโล|เมก|เค))", text, re.I)):
        letter, size, code = m[1].upper(), int(m[2]) * 10 ** int(m[3]), (m[1] + m[2] + m[3]).upper()
    elif about and (m := re.search(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(กิโล|เค|เมก|k|m)?\s*(โอห์?ม|ohm|Ω)?(?![a-z0-9])", text, re.I)) and (m[2] or m[3]):
        size, code = float(m[1]) * {"k": 1e3, "กิโล": 1e3, "เค": 1e3, "m": 1e6, "เมก": 1e6}.get((m[2] or "").lower(), 1), ""
    if not size:
        return None
    lines = [f"{code} = {show(size)}" if code else f"ค่าเต็ม {show(size)}", f"วัดขาริมกับขาริมได้ {show(size)} ตลอด ส่วนขากลางกับขาริมหมุนแล้วเปลี่ยนตั้งแต่ใกล้ 0 ถึง {show(size)}"]
    if letter in ("A", "B", "C"):
        lines.append({"A": "ตัว A คือหมุนแล้วค่าเปลี่ยนแบบเสียง (ลอการิทึม) เหมาะทำปุ่มความดัง", "B": "ตัว B คือหมุนแล้วค่าเปลี่ยนสม่ำเสมอ (เชิงเส้น) หมุนครึ่งทางได้ครึ่งค่า",
                      "C": "ตัว C คือแบบเสียงกลับด้าน"}[letter] + " ยี่ห้อยุโรปบางรายใช้ตัวอักษรสลับกัน วัดตอนหมุนครึ่งทางจะรู้แน่")
    elif code:
        lines.append(f"อ่านจาก {code.lstrip('ABCW')[:2]} ตามด้วยศูนย์ {code[-1]} ตัว หน่วยเป็นโอห์ม")
    return "\n".join(lines), show(size)


FILLER = (r"กี่|โอห์ม|เท่า|ไหร่|อะไร|ไร|คือ|ครับ|คับ|ค่ะ|คะ|นะ|ค่า|ได้|ตัวต้านทาน|ต้านทาน|ความ|ตัว|นี้|นี่|มี|สี|แถบ|อ่าน|ว่า|ยังไง|ช่วย|หน่อย|ให้|ที่|ที|เป็น|บอก|จ้า|วะ|อะ|"
          r"กับ|และ|แล้ว|ก็|ต่อด้วย|ตามด้วย|ของ|คิด|ดู|เรียง|จาก|ซ้าย|ขวา|ไป|ถ้า|อยาก|รู้|มัน|[\s,./>?=+|_\-–—\da-zA-Z]")


def table():
    """ตารางสีครบทุกสี"""
    lines = []
    for name, digit, times, last in COLORS.values():
        lines.append(f"{name}: " + (f"เลข {digit}, " if digit is not None else "") + f"คูณ {times:,.10g}" + (f", คลาดเคลื่อน ±{last:g}%" if last else ""))
    return ("สีของตัวต้านทาน (R)\n" + "\n".join(lines) + "\n\nวิธีอ่าน\n4 แถบ: เลข เลข ตัวคูณ คลาดเคลื่อน\n5 แถบ: เลข เลข เลข ตัวคูณ คลาดเคลื่อน"
            "\nเช่น น้ำตาล ดำ แดง ทอง = 10 × 100 = 1 kΩ ±5%\nพิมพ์สีเรียงมาได้เลย เดี๋ยวคิดค่าให้")


def told(question):
    """ค่าจากสีที่คนพิมพ์มา ใช้เฉพาะตอนครบ 4 แถบขึ้นไปและเป็นค่าที่มีขายจริง ถ้าไม่ใช่คืนคำว่าง"""
    colors, text = colors_in(question), answer(question) or ""
    colors = colors[::-1] if colors and colors[0] in ("gold", "silver") else colors
    if len(colors) < 4 or "ไม่ใช่ค่าที่มีขาย" in text or not text.startswith(thai(colors) + " = "):
        return ""
    ohms, percent = value(colors)[:2]
    return f"{show(ohms)} ±{percent:g}%"


def answer(question):
    """ตอบคำถามเรื่องสี ถ้าไม่ใช่เรื่องนี้คืน None"""
    if text := led(question) or cap(question):
        return text
    colors = colors_in(question)
    about_r = re.search(r"(?<![a-z])r(?![a-z])|ต้านทาน|โอห์?ม|แถบ|รีซิสเตอร์|resistor", question, re.I)
    if not colors and not re.search(r"\d", question) and (re.search(r"ตารางสี|รหัสสี|โค้ดสี|color code", question, re.I)
            or about_r and "สี" in question and re.search(r"แต่ละ|ทุก|ตาราง|ทั้งหมด|อะไรบ้าง|ยังไง|อย่างไร|วิธี|ไง|หมายถึง|ความหมาย|มีสี|^\W*r\W*สี", question, re.I)):
        return table()
    if len(colors) >= 3:
        if len(colors) > 6:
            return "ตัวต้านทานมีไม่เกิน 6 แถบ ลองพิมพ์สีใหม่ เรียงจากด้านที่แถบชิดขอบ"
        back = colors[::-1]
        if colors[0] in ("gold", "silver"):     # ทองกับเงินอยู่ท้ายเสมอ แปลว่าพิมพ์กลับด้าน
            colors, back = back, colors
        # คำที่อ่านไม่ออกคั่นอยู่ หรือมี 3 สีแต่จบด้วยทอง/เงิน แปลว่าตกไปสีหนึ่ง คิดต่อจะได้ค่าผิด
        every = "|".join(sorted(WORDS, key=len, reverse=True))
        part = question if len(colors) == 3 else re.search(rf"(?:{every}).*(?:{every})", question, re.S)[0]
        strange = re.sub(FILLER, "", re.sub(every, " ", part))
        if strange or len(colors) == 3 and colors[2] in ("gold", "silver"):
            return f"อ่านได้แค่ {thai(colors)}" + (f" แต่ไม่เข้าใจคำว่า \"{strange}\"" if strange else " น่าจะขาดไปหนึ่งสี") + " พิมพ์สีมาใหม่ให้ครบทุกแถบ จะได้ไม่คิดค่าผิด"
        got = value(colors)
        if not got:
            return f"{thai(colors)} อ่านเป็นค่าไม่ได้ ลองดูสีอีกที หรืออ่านจากอีกด้าน" + (f" ถ้าอ่านกลับด้านจะได้ {show(value(back)[0])}" if value(back) else "")
        text = f"{thai(colors)} = {show(got[0])} คลาดเคลื่อน ±{got[1]:g}%" + ("\nคิดแบบ 3 แถบ ถ้าบนตัวมีมากกว่านี้ พิมพ์มาให้ครบ" if len(colors) == 3 else "")
        if not is_made(colors):
            text += "\nค่านี้ไม่ใช่ค่าที่มีขายทั่วไป ลองดูสีอีกที" + (f" ถ้าอ่านจากอีกด้านจะได้ {show(value(back)[0])}" if value(back) and is_made(back) else "")
        return text
    # พิมพ์มาแต่ชื่อสี แต่ไม่ครบแถบ
    if colors and not re.search(r"\d", question) and not re.sub(FILLER.replace("a-zA-Z", ""), "", re.sub("|".join(sorted(WORDS, key=len, reverse=True)), " ", question)):
        if len(colors) == 2 or "สี" not in question:
            return f"ได้มาแค่ {thai(colors)} ยังคิดค่าไม่ได้ ช่วยบอกให้ครบทุกแถบ เช่น น้ำตาล ดำ แดง ทอง"
    if "สี" not in question:
        return None
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(k|m|กิโล|เมก|เค)?(?!\s*(?:v\b|โวล|แถบ|[\d.]))\s*(?:โอห์?ม|ohm|Ω|r\b)?", question, re.I):
        times = {"k": 1e3, "กิโล": 1e3, "เค": 1e3, "m": 1e6, "เมก": 1e6}.get((m[2] or "").lower(), 1)
        bands = bands_for(float(m[1]) * times)
        if bands and re.search(r"โอห์?ม|ohm|Ω|\d\s*(k|m|r)\b|กิโล|เมก|ต้านทาน|แถบ", question, re.I):
            return f"{show(float(m[1]) * times)} คือ\n" + "\n".join(f"{len(b)} แถบ: {thai(b)}" for b in bands)
    if len(colors) == 1 and re.search(r"เลข|ค่า|โอห์ม|แถบ|ต้านทาน", question) and not re.search(r"led|ไฟ|หลอด|สาย", question, re.I):
        name, digit, times, last = COLORS[colors[0]]
        return (f"สี{name}: " + (f"เลข {digit}, " if digit is not None else "") + f"ตัวคูณ {times:,.10g}" + (f", คลาดเคลื่อน ±{last:g}%" if last else "")
                + "\nจะรู้ค่าต้องบอกสีให้ครบทุกแถบ เช่น น้ำตาล ดำ แดง ทอง")
    if len(colors) == 2 and re.search(r"ต้านทาน|แถบ|โอห์ม|ค่า", question):
        return "บอกมาแค่ 2 สี ยังคิดค่าไม่ได้ ต้องครบทุกแถบ เช่น น้ำตาล ดำ แดง ทอง"
    return None
