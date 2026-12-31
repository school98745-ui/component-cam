"""
ทำตารางข้อมูลเบอร์ยอดนิยม: popular_parts.txt + คลัง KiCad -> parts_table.json
ชื่อขา คำอธิบายอังกฤษ และลิงก์ดาต้าชีตมาจาก KiCad (CC BY-SA 4.0) เบอร์ที่ไม่เจอจะบอกไว้ ไม่เดาให้
extra_parts.json คือขาที่อ่านเองจากดาต้าชีตของผู้ผลิต และลิงก์สำรองเมื่อลิงก์แรกโหลดไม่ได้

วิธีใช้: python -I 1_Make_Parts_Table.py
"""
import glob
import json
import re

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

KICAD = "D:/deep pro/Datasheets/kicad"
LIST = "popular_parts.txt"
EXTRA = "extra_parts.json"
OUT = "../parts_table.json"

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def read_blocks(text):
    """อ่านวงเล็บซ้อนของไฟล์ KiCad ให้เป็น list ซ้อนกัน"""
    stack = [[]]
    for quoted, bracket, word in re.findall(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()"]+)', text):
        if bracket == "(":
            stack.append([])
        elif bracket == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(quoted or word)
    return stack[0][0]


def get(block, key):
    return [b for b in block if isinstance(b, list) and b and b[0] == key]


KIND = {"input": "เข้า", "output": "ออก", "open_collector": "ออก", "tri_state": "ออก", "bidirectional": "เข้า/ออก",
        "passive": "ช่องสัญญาณ"}


def pin_name(name, kind, unit):
    """ทำชื่อขาให้อ่านง่าย เช่น ~{OE} เป็น /OE และขาที่ไม่มีชื่อบอกว่าเข้าหรือออก"""
    name = KIND.get(kind, "ไม่มีชื่อ") if name in ("~", "") else name
    name = re.sub(r"~\{(.*?)\}", r"/\1", name)
    name = re.sub(r"[_^]\{(.*?)\}", r"\1", name)
    return name + (f" (ตัวที่ {unit})" if unit else "")


def pins_of(symbol):
    """เลขขา -> ชื่อขา ถ้าในตัวเดียวมีหลายชุด บอกด้วยว่าขานี้ของชุดไหน"""
    units = {}      # เลขชุด -> ขาทั้งหมดของชุดนั้น
    for part in get(symbol, "symbol"):
        number = int(part[1].split("_")[-2])
        for pin in get(part, "pin"):
            units.setdefault(number, {})[get(pin, "number")[0][1]] = (get(pin, "name")[0][1], pin[1])
    # ชุดที่มีแต่ขาไฟเลี้ยงไม่นับเป็นตัว
    real = [u for u, pins in units.items() if u and any(kind not in ("power_in", "no_connect") for n, kind in pins.values())]
    return {p: pin_name(name, kind, u if len(real) > 1 and u in real else 0)
            for u, pins in units.items() for p, (name, kind) in pins.items()}


def load_kicad():
    symbols = {}
    for path in sorted(glob.glob(KICAD + "/*.kicad_sym")):
        with open(path, encoding="utf-8") as f:
            found = {s[1]: s for s in get(read_blocks(f.read()), "symbol")}
        for name, s in found.items():
            top = s
            while get(top, "extends"):          # เบอร์ที่ใช้ขาร่วมกับเบอร์อื่น
                top = found[get(top, "extends")[0][1]]
            info = {p[1]: p[2] for p in get(s, "property")}
            symbols.setdefault(name, {"pins": pins_of(top), "description": info.get("Description", ""),
                                      "datasheet": info.get("Datasheet", ""), "package": info.get("Footprint", "").split(":")[-1]})
    return symbols


def main():
    kicad, table, missing, group = load_kicad(), {}, [], ""
    with open(EXTRA, encoding="utf-8") as f:
        extra = json.load(f)
    with open(LIST, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("["):
                group = line.strip("[]")
            elif line and not line.startswith("#"):
                name, use, *other = [x.strip() for x in line.split("|")]
                tries = [name] + (other[0].split() if other else [])
                hit = next((t for t in tries if t in kicad), None)
                if not hit and name not in extra:
                    missing.append(name)
                table[name] = {"group": group, "use": use, "kicad": hit, **(kicad[hit] if hit else {}), **extra.get(name, {})}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(table, f, ensure_ascii=False, indent=1)
    print("ทั้งหมด", len(table), "เบอร์ มีข้อมูล", len(table) - len(missing))
    print("ไม่เจอ:", missing)


if __name__ == "__main__":
    main()
