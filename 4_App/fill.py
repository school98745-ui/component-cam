"""ถามให้ครบ: คนบอกสี ค่า หรือเบอร์มาไม่ครบ ให้ถามต่อ แล้วเอาคำตอบใหม่ไปต่อกับของเดิม ไม่เดาส่วนที่ขาด

before = ของที่บอกมาแล้วแต่ยังไม่ครบ หน้าเว็บจำไว้ให้ มี 5 แบบ
    color:brown black red   สียังไม่ครบแถบ
    value:1000              รู้ค่าโอห์ม ยังไม่รู้ ±
    count:220               รู้ตัวเลข ยังไม่รู้หน่วย
    name:BC                 เบอร์ยังไม่ครบ
    cap:1000000 หรือ cap:0   เป็น C รู้ความจุ (pF) แล้วแต่ยังไม่รู้โวลต์ หรือยังไม่รู้อะไรเลย
"""
import re

import ohm
import parts
import typo

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================
ENOUGH = r"แค่นี้|เท่านี้|มีแค่|แค่นั้น|ครบแล้ว|หมดแล้ว|ไม่มีแล้ว|ไม่มี(แถบ|สี)?(อีก|เพิ่ม|ต่อ)"      # คนบอกว่ามีแค่นี้
ASKING = r"กี่|อะไร|ไหร่|ไหม|มั้ย|หรอ|เหรอ|ยังไง|ทำไม|สีไร|\?"      # เป็นคำถาม ไม่ใช่คำตอบ
MORE_FILLER = r"สุดท้าย|ลืม|ด้วย|เพิ่ม|อีก|ขอโทษ|โทษ|น่าจะ|ประมาณ|เลย|ค้าบ|อ่ะ|ท้าย|รีซิสเตอร์|อันนี้|อัน|ผม|เรา|[()±%]"
UNIT = {"": 1, "k": 1e3, "กิโล": 1e3, "เค": 1e3, "m": 1e6, "เมก": 1e6, "เมกะ": 1e6}
CAP_WORD = r"ตัวเก็บประจุ|คาปาซิเตอร์?|คาปา|เซรามิก|อิเล็กโทรไลต์|กระป๋อง|ฟิล์ม|capacitor|ceramic|ซี(?![ก-ฮ])|(?<![a-z\d])c(?![a-z\d])|เลข|ค่า|เบอร์|เขียนว่า|บนตัว|แบบ|แบน"
CAN_WORD, FLAT_WORD = r"กระป๋อง|อิเล็กโทรไลต์", r"เซรามิก|ฟิล์ม|ceramic|แบน"
NOT_NAME = {"IC", "LED", "AC", "DC", "NO", "OK", "AI", "ESP", "USB"}
# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def rest_of(text):
    """ตัดคำที่ไม่มีความหมายออก เหลืออะไรแปลว่ามีเรื่องอื่นปนอยู่"""
    return re.sub(ohm.FILLER.replace(r"\da-zA-Z", ""), "", re.sub(MORE_FILLER, "", text))


def ask_color(colors):
    """สีครบไหม คืน (คำถามกลับ, before) ถ้าครบแล้วคืน None"""
    names, metal = ohm.thai(colors), ("gold", "silver")
    if colors[0] in metal or colors[-1] in metal and len(colors) >= 3 or len(colors) > 4:
        return None         # มีทองหรือเงินแล้ว หรือ 5 แถบขึ้นไป ให้ตัวคิดค่าตอบ
    keep = "color:" + " ".join(colors)
    got = ohm.value(colors)
    if len(colors) < 3:
        return f"ได้มาแค่ {names} ยังคิดค่าไม่ได้ครับ มีสีต่อจากนี้อีกไหม ส่วนใหญ่มี 4 หรือ 5 แถบ", keep
    if len(colors) == 3:
        value = f"ถ้าเป็นแบบ 4 แถบจะได้ {ohm.show(got[0])} แต่" if got else ""
        return f"ได้มา 3 สีคือ {names} {value}ยังไม่รู้ค่าบวกลบ (±) ครับ แถบสุดท้ายสีอะไร ส่วนใหญ่เป็นทอง หรือว่ามีแค่นี้", keep
    value = f"ถ้ามีแค่ 4 แถบจะได้ {ohm.show(got[0])} ±{got[1]:g}% แต่" if got else ""
    return f"ได้มา 4 สีคือ {names} {value}น่าจะเป็นแบบ 5 แถบที่ยังขาดสีสุดท้ายครับ มีอีกสีไหม หรือว่ามีแค่นี้", keep


def enough(kind, old):
    """คนบอกว่ามีแค่นี้ คืน (คำตอบ, ค่าที่ได้)"""
    if kind == "color":
        colors = old.split()
        got = ohm.value(colors)
        if got:
            told = f"{ohm.show(got[0])} ±{got[1]:g}%"
            odd = "" if ohm.is_made(colors) else "\nแต่ไม่ใช่ค่าที่มีขายทั่วไป ลองดูสีอีกที"
            return f"{ohm.thai(colors)} มี {len(colors)} แถบ = {told}" + odd, "" if odd else told
        return f"{ohm.thai(colors)} มีแค่นี้ยังคิดค่าไม่ได้ครับ ผมจะไม่เดา ลองดูอีกทีว่ามีแถบที่จางหรือโดนบังไหม หรือใช้มิเตอร์วัด", ""
    if kind == "value":
        told = f"{ohm.show(float(old))} (ไม่รู้ค่า ±)"
        return f"รับทราบครับ R ตัวนี้ {ohm.show(float(old))} ส่วนค่าบวกลบยังไม่รู้", told
    if kind == "count":
        return f"มีแค่เลข {old} ยังไม่รู้หน่วย ผมจะไม่เดาครับ ลองดูแถบสีหรือใช้มิเตอร์วัด", ""
    return f"มีแค่ {old} ยังบอกไม่ได้ว่าเป็นเบอร์ไหนครับ ผมจะไม่เดา ลองส่องไฟเฉียงๆ หรือใช้มือถือซูมดูตัวหนังสือ", ""


def cap(question, old, kind):
    """คนบอกค่าบน C มา คืน (คำตอบ, ค่าที่ได้, before ใหม่) ถ้าไม่ใช่เรื่องนี้คืน None"""
    kind = "can" if re.search(CAN_WORD, question) else "flat" if re.search(FLAT_WORD, question, re.I) else kind
    pf, volt, more, left = ohm.cap_mark(question, kind)
    if old and re.search(ENOUGH, question) and not pf and not volt:
        return (f"รับทราบครับ C ตัวนี้ {ohm.farad(old)} แต่ไม่รู้ว่าทนกี่โวลต์ ผมจะไม่เดา ถ้าจะใช้ให้หาตัวที่มีโวลต์พิมพ์ชัดๆ ดีกว่า", ohm.farad(old), "")
    left = re.sub(CAP_WORD, " ", left, flags=re.I)
    number = re.search(r"\d+(?:\.\d+)?", left)
    if rest_of(re.sub(r"[/,xX+\-]|\d+(\.\d+)?\s*(°?c\b|องศา)?", " ", left, flags=re.I)):
        return None
    pf = pf or old
    if not pf and number and kind != "flat":
        if not kind:
            return f"{number[0]} อยู่บน C แบบไหนครับ ถ้ากระป๋องพิมพ์ {number[0]}uF ถ้าแบนๆ พิมพ์ว่า เซรามิก {number[0]}", "", "cap:0"
        return f"{number[0]} หน่วยอะไรครับ บนกระป๋องมักเป็น µF เช่น {number[0]}uF ถ้ามีโวลต์ด้วยพิมพ์มาพร้อมกันได้เลย", "", "cap:0"
    if not pf and volt:
        return f"ได้โวลต์มาแล้วคือ {volt:g} V แต่ยังไม่รู้ความจุ {ohm.ASK_CAP[kind]}", "", "cap:0"
    if not pf:
        return "รับทราบครับว่าเป็นตัวเก็บประจุ " + ohm.ASK_CAP[kind], "", "cap:0"
    told = ohm.farad(pf) + more + (f" {volt:g} V" if volt else "")
    if volt:
        return f"รับทราบครับ C ตัวนี้ {told} ใช้กับไฟไม่เกิน {volt:g} V เผื่อไว้ควรใช้ไม่เกินราว {volt / 1.5:.2g} V" + ("\nมีขั้ว ข้างที่มีแถบคือขั้วลบ ห้ามต่อกลับ" if kind == "can" else ""), told, ""
    if kind == "can" or pf >= 1e6:
        return f"รับทราบครับ {told} แต่ยังไม่รู้ว่าทนกี่โวลต์ บนตัวมีเลขที่ตามด้วย V ไหมครับ หรือว่ามีแค่นี้", "", f"cap:{pf:g}"
    return f"รับทราบครับ C ตัวนี้ {told}\nถ้าไม่มีโวลต์พิมพ์ไว้ แปลว่าผมไม่รู้ว่าทนกี่โวลต์ ต้องดูดาต้าชีตของรุ่น", told, ""


def fill(question, before="", holding_r=False, holding_c=""):
    """คืน (คำถามที่ต่อกันแล้ว, คำตอบ, ค่า R ที่ได้, before ใหม่) คำตอบว่าง = ให้แชทปกติตอบต่อ"""
    question = parts.join_name(typo.clean(question))
    kind, _, old = before.partition(":")
    colors = ohm.colors_in(question)
    every = "|".join(sorted(ohm.WORDS, key=len, reverse=True))
    asking = re.search(ASKING, question)

    # ตัวเก็บประจุ
    here = kind == "cap" or holding_c or re.search(CAP_WORD.split("|เลข")[0], question, re.I)
    if not holding_c and kind != "cap" and ohm.cap(question):
        here = False        # ถามรหัสเฉยๆ ไม่ได้ถืออยู่ ให้ ohm.py ตอบพร้อมวิธีอ่าน
    if here and not colors and not asking and not parts.numbers_asked(question)[0] and (kind == "cap" or re.search(r"\d|" + CAP_WORD.split("|เลข")[0], question, re.I)):
        if found := cap(question, float(old) if kind == "cap" else 0, holding_c):
            return question, *found

    if kind and kind != "cap" and not colors and re.search(ENOUGH, question):
        return question, *enough(kind, old), ""

    # สี
    if colors and not rest_of(re.sub(ENOUGH, "", re.sub(every, " ", question))) and not (asking and len(colors) < 3):
        if kind == "value" and len(colors) == 1:
            last = ohm.COLORS[colors[0]][3]
            if last is None:
                return question, f"สี{ohm.thai(colors)}ไม่ใช่สีที่ใช้บอกค่าบวกลบครับ ลองดูแถบสุดท้ายอีกที ส่วนใหญ่เป็นทอง เงิน หรือน้ำตาล", "", before
            told = f"{ohm.show(float(old))} ±{last:g}%"
            return question, f"ครบแล้วครับ R ตัวนี้ {told}", told, ""
        if kind == "color" and len(colors) <= 2:
            colors = old.split() + colors
        if re.search(ENOUGH, question):
            return question, *enough("color", " ".join(colors)), ""
        if ask := ask_color(colors):
            return question, ask[0], "", ask[1]
        return ohm.thai(colors), "", "", ""

    # ค่า ± อย่างเดียว เช่น 5%
    if kind in ("value", "color") and (m := re.fullmatch(r"\D*?(\d+(?:\.\d+)?)\s*(?:%|เปอร์เซ็น\S*)\D*", question)):
        size = float(old) if kind == "value" else (ohm.value(old.split()) or [0])[0] if len(old.split()) == 3 else 0
        if size:
            told = f"{ohm.show(size)} ±{float(m[1]):g}%"
            return question, f"ครบแล้วครับ R ตัวนี้ {told}", told, ""

    # ค่าโอห์ม เช่น 1k, 4k7, 220 โอห์ม
    if (holding_r or kind in ("count", "value")) and not asking and not parts.numbers_asked(question)[0]:
        text = f"{old} {question}" if kind == "count" and not re.search(r"\d", question) else question
        text = re.sub(r"(\d+)\s*([kmKM])\s*(\d)(?!\d)", r"\1.\3\2", text)          # 4k7 = 4.7k
        text = re.sub(r"(?<![A-Za-z])[rR](?=\s*\d)", "", text)
        m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(เมกะ|เมก|กิโล|เค|[kKmM])?\s*(โอห์?ม|ohms?|Ω|[rR](?![a-zA-Z]))?(?:\s*±?\s*(\d+(?:\.\d+)?)\s*%)?", text)
        if m and float(m[1]) and not rest_of(text.replace(m[0], " ", 1)):
            if not m[2] and not m[3]:
                return question, f"{m[1]} หน่วยอะไรครับ โอห์ม หรือ k (กิโลโอห์ม)", "", f"count:{m[1]}"
            size = float(m[1]) * UNIT[(m[2] or "").lower()]
            if m[4]:
                told = f"{ohm.show(size)} ±{float(m[4]):g}%"
                return question, f"รับทราบครับ R ตัวนี้ {told}", told, ""
            return question, f"รับทราบครับ {ohm.show(size)} แต่ยังไม่รู้ค่าบวกลบ (±) แถบสุดท้ายสีอะไรครับ หรือว่ามีแค่นี้", "", f"value:{size:g}"

    # เบอร์ยังไม่ครบ เช่น BC, IRF, 2N
    if kind == "name" and (m := re.fullmatch(r"\s*([A-Za-z0-9.\-]*\d[A-Za-z0-9.\-]*)\s*(?:ครับ|คับ|ค่ะ|คะ)?\s*", question)) and not parts.clean(m[1]).startswith(parts.clean(old)) \
            and not (re.search(r"[A-Za-z]\d", m[1]) and parts.lookup(m[1])):
        question = old + m[1]
    word = re.sub(r"เบอร์|คือ|เป็น|ครับ|คับ|ค่ะ|คะ|ขึ้นต้น(ด้วย|ว่า)?|เขียนว่า|เห็นแค่|ตัว|ไอซี|ทรานซิสเตอร์|มอสเฟต|[\s.\-]", "", question)
    key = parts.clean(word)
    if re.fullmatch(r"[A-Za-z0-9]{2,6}", word) and re.search(r"[A-Za-z]", word) and key not in NOT_NAME and not parts.lookup(word) \
            and sum(n.startswith(key) for n in parts.NAMES) > 0:
        return question, f"ได้มาแค่ {key} เบอร์น่าจะยังไม่ครบครับ มีตัวเลขหรือตัวหนังสือต่อจากนี้ไหม หรือว่ามีแค่นี้", "", f"name:{key}"
    return question, "", "", ""
