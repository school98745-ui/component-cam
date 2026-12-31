"""
ตัวดูภาพ: รับภาพ 1 รูป แล้วบอกว่ามีอุปกรณ์อะไร อยู่ตรงไหน มั่นใจกี่เปอร์เซ็นต์

มี 2 ชุด
    MODEL_FILE  ดูทั้งภาพ เปลี่ยนเป็นโมเดลที่เทรนเองได้ที่บรรทัดเดียว
    CLOSE_FILES ดูของที่ถือใกล้กล้องในกรอบเล็ง 2 โมเดลช่วยกันดู ตัวละ 3 มุม แล้วเฉลี่ยคะแนน แม่นกว่าดูครั้งเดียว
    NEW_FILE    ผู้เชี่ยวชาญเฉพาะ R ปรับค่าได้กับ LDR ที่ 2 โมเดลแรกไม่เคยเห็นหลายแบบ ของอื่นไม่เชื่อตัวนี้
    CD_FILE     ผู้เชี่ยวชาญเฉพาะตัวเก็บประจุ ไดโอด และเซนเซอร์ความชื้น
    SMALL_FILE  ใช้แทน CD_FILE เฉพาะของชิ้นเล็กในโหมดดูทั้งภาพ
ค่าโอห์มอ่านโดย bands.py ส่วนเบอร์ไอซียังอ่านไม่ได้ แชทจะขอให้คนพิมพ์
"""
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from ultralytics import YOLO

import bands

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

MODEL_FILE = "models/laptop_hand.pt"      # เทรนต่อจาก circuitcoach.pt ให้รู้จักฉากคนถือของ
IMAGE_SIZE = 640        # ขนาดภาพที่ส่งเข้าโมเดล
MIN_CONF = 0.40         # ต่ำกว่านี้ไม่แสดงเลย

CLOSE_FILES = ["models/close_hand.pt", "models/close_hand2.pt"]    # ใช้กับกรอบเล็ง สอนด้วยภาพระยะใกล้ รอบ 3 กับรอบ 4
CLOSE_SIZE = 320
CLOSE_CONF = 0.30       # คะแนนเฉลี่ยต่ำกว่านี้ไม่แสดง
CLOSE_SURE = 0.45       # ถึงเท่านี้ถือว่ามั่นใจ เลือกจากภาพซ้อมมือสั่น
NEW_FILE = "models/close_new.pt"           # รอบ 7
NEW_KINDS = {"Taper-Potentiometer", "Trimmer-Potentiometer", "LDR-Sensor"}
NEW_SURE = 0.55         # ผู้เชี่ยวชาญต้องได้เท่านี้ถึงจะมั่นใจ เลือกจากชุด val
CD_FILE = "models/close_cd.pt"             # รอบ 6
SMALL_FILE = "models/close_small.pt"       # รอบ 8 สอนด้วยของเล็กวางบนโต๊ะ ของใหญ่หรือถือใกล้กล้องใช้รอบ 6 ดีกว่า
CD_KINDS = {"Capacitor-10mf", "Low-Voltage-Ceramic-Capacitor", "Film-Capacitor", "Diode", "Humidity-Sensor"}
CD_SURE = 0.50
AGREE = 0.80            # 2 โมเดลแรกกับผู้เชี่ยวชาญตอบเหมือนกัน คะแนนรวมถึงเท่านี้ถือว่ามั่นใจ
OLD_SURE = 0.55         # C หรือไดโอดที่ 2 โมเดลแรกมั่นใจเท่านี้แล้ว และผู้เชี่ยวชาญไม่ค้าน ให้เชื่อได้เลย
WHOLE = {"Resistor", "BJT-Transistor", "IC-Chip", "Capacitor-10mf", "Low-Voltage-Ceramic-Capacitor", "Film-Capacitor"}   # ต้องเห็นทั้งตัว
VIEWS = [(0, 1, False), (0.14, 0.72, False), (0, 1, True)]     # (ขอบที่ตัดออก, เหลือกี่ส่วน, กลับซ้ายขวาไหม)
BRIGHTER = 0.6          # ตอนย้อนแสง โมเดลที่ 2 ดูภาพที่เพิ่มความสว่างแทน (ยิ่งน้อยยิ่งสว่าง 1 = ไม่เพิ่ม)

R_BANDS = 3             # ไม่แน่ใจ หรือตอบว่าไดโอด แต่อ่านแถบสีได้ตั้งแต่กี่แถบ ให้ถือว่าเป็น R (วัดกับไดโอด 70 ภาพ ไม่มีภาพไหนอ่านได้ถึง 3 แถบ)

MANY_MOST = 30          # ดูหลายชิ้น: ซูมดูไม่เกินกี่ชิ้นต่อภาพ
MANY_SPOT = 0.15        # คะแนนแค่นี้ก็นับว่า "น่าจะมีของ" แล้วซูมไปดูให้ชัดอีกที
MANY_WIDE = 3.2         # ซูมให้กว้างกี่เท่าของตัวของ แคบกว่านี้ทายของที่ไม่มีจริงบ่อยขึ้น (เลือกจากชุด val)
MANY_OLD = 0.70         # ดูทั้งภาพแล้วมั่นใจเท่านี้ ไม่ต้องซูมซ้ำ

TOO_DARK = 60           # ความสว่างเฉลี่ยต่ำกว่านี้ เตือนว่ามืด (เต็ม 255)
TOO_BRIGHT = 0.20       # ส่วนที่ขาวจ้าในภาพเกินนี้ เตือนว่าย้อนแสง
TOO_BLUR = 0.85         # ความคมของขอบต่ำกว่านี้ เตือนว่าเบลอ จับได้เฉพาะภาพที่เบลอหนัก

# ชื่อไทยครบทุกชนิด (ไม่ใส่ค่าความจุ เพราะโมเดลดูแค่หน้าตา ยังไม่ได้อ่านค่าบนตัว)
THAI = {
    "1-5-Volt-Battery": "ถ่าน 1.5V",
    "3-3-Volt-Battery": "ถ่านลิเธียมทรงกระบอก",
    "7-Segment-Display": "จอ 7 ส่วน",
    "9-Volt-Battery": "ถ่าน 9V",
    "Arduino-Mega": "Arduino Mega",
    "Arduino-Nano": "Arduino Nano",
    "Arduino-Uno": "Arduino Uno",
    "BJT-Transistor": "ทรานซิสเตอร์ (หรือมอสเฟต)",
    "Bluetooth-Module": "โมดูลบลูทูธ",
    "Breadboard": "เบรดบอร์ด",
    "Bridge-Rectifier": "บริดจ์ไดโอด",
    "Buck-Converter": "โมดูลลดแรงดัน (Buck)",
    "Buzzer": "บัซเซอร์",
    "Capacitor-10mf": "ตัวเก็บประจุ (อิเล็กโทรไลต์)",
    "Capacitor-470mf": "ตัวเก็บประจุ (อิเล็กโทรไลต์)",
    "DC-Motor": "มอเตอร์ DC",
    "Diode": "ไดโอด",
    "ESP32": "ESP32",
    "ESP32-CAM": "ESP32-CAM",
    "FT-232-USB-Serial-Module": "โมดูล USB-Serial FT232",
    "Film-Capacitor": "ตัวเก็บประจุ (ฟิล์ม)",
    "Fuse": "ฟิวส์",
    "Fuse-Base": "ฐานฟิวส์",
    "GSM-Module": "โมดูล GSM",
    "Gas-Sensor": "เซนเซอร์แก๊ส",
    "Heat-Sink": "ฮีตซิงก์",
    "High-Voltage-Ceramic-Capacitor": "ตัวเก็บประจุ (เซรามิกแรงดันสูง)",
    "Humidity-Sensor": "เซนเซอร์ความชื้น",
    "IC-Base-14-Pin": "ซ็อกเก็ตไอซี 14 ขา",
    "IC-Base-28-Pin": "ซ็อกเก็ตไอซี 28 ขา",
    "IC-Chip": "ไอซี",
    "IGBT": "IGBT",
    "IR-Sensor": "เซนเซอร์ IR",
    "Inductor": "ตัวเหนี่ยวนำ",
    "Jumper-Wire": "สายจัมเปอร์",
    "Keypad": "คีย์แพด",
    "LCD-Display": "จอ LCD",
    "LDR-Sensor": "LDR",
    "LED-Light": "LED",
    "Low-Voltage-Ceramic-Capacitor": "ตัวเก็บประจุ (เซรามิก)",
    "MLC-Capacitor": "ตัวเก็บประจุ (MLCC)",
    "MOSFET": "มอสเฟต",
    "Motion-Sensor": "เซนเซอร์ตรวจการเคลื่อนไหว (PIR)",
    "Motor-Driver": "บอร์ดขับมอเตอร์",
    "NTC-Thermistor": "เทอร์มิสเตอร์ NTC",
    "OLED-Display": "จอ OLED",
    "Pin-Header": "พินเฮดเดอร์",
    "Push-Switch": "สวิตช์กด",
    "RFID-Scanner": "เครื่องอ่าน RFID",
    "Raindrops-Module": "เซนเซอร์น้ำฝน",
    "Relay-Module": "โมดูลรีเลย์",
    "Resistor": "ตัวต้านทาน",
    "Rocker-Switch": "สวิตช์กระดก",
    "Servo-Motor": "เซอร์โวมอเตอร์",
    "Soil-Moisture-Sensor": "เซนเซอร์ความชื้นดิน",
    "Sonar-Sensor": "เซนเซอร์อัลตราโซนิก",
    "TCRT5000": "TCRT5000",
    "Tact-Switch": "สวิตช์กดเล็ก (Tact)",
    "Taper-Potentiometer": "โพเทนชิโอมิเตอร์ (R ปรับค่าได้)",
    "Trimmer-Potentiometer": "ทริมพอต (R ปรับค่าได้)",
    "Water-Sensor": "เซนเซอร์ระดับน้ำ",
    "Zener-Diode": "ซีเนอร์ไดโอด",
}

# หน้าตาแยกกันไม่ออก หรือไม่ต้องแยก ตอบเป็นชื่อเดียว แล้วให้แชทถามเบอร์จากคนแทน
GROUP = {
    "MOSFET": "BJT-Transistor",
    "IGBT": "BJT-Transistor",
    "Capacitor-470mf": "Capacitor-10mf",
    "High-Voltage-Ceramic-Capacitor": "Low-Voltage-Ceramic-Capacitor",
    "MLC-Capacitor": "Low-Voltage-Ceramic-Capacitor",
    "Zener-Diode": "Diode",         # ซีเนอร์กับ 1N4148 เป็นแก้วเหมือนกัน ต้องดูเบอร์
}

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

model = YOLO(MODEL_FILE)
close_models = [YOLO(f) for f in CLOSE_FILES]
new_model = YOLO(NEW_FILE)
cd_model = YOLO(CD_FILE)
small_model = YOLO(SMALL_FILE)
one_worker = ThreadPoolExecutor(1)      # ให้โมเดลทำงานในเธรดเดียวตลอด ดูทีละภาพ และเร็วกว่าเปลี่ยนเธรดทุกภาพ


def read_image(data):
    """แปลงไฟล์ภาพที่ส่งมาเป็นภาพ ถ้าไม่ใช่ภาพได้ None"""
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def middle_light(image):
    """ของกลางภาพสว่างแค่ไหน (0-255) ไม่นับฉากหลังที่ขาวจ้า หน้าเว็บใช้สั่งกล้องรับแสงเพิ่มหรือลด"""
    H, W = image.shape[:2]
    gray = cv2.cvtColor(image[H // 4:H * 3 // 4 + 1, W // 4:W * 3 // 4 + 1], cv2.COLOR_BGR2GRAY)
    part = gray[gray <= 240]
    return int(np.median(part)) if part.size else 255


def back_light(image):
    """ย้อนแสงไหม ดูว่าในภาพมีส่วนที่ขาวจ้าเยอะไหม"""
    gray = cv2.cvtColor(cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return (gray > 240).mean() > TOO_BRIGHT


def problem(image):
    """ภาพมืด ย้อนแสง หรือเบลอไหม คืน "dark" "back" "blur" หรือ "" """
    gray = cv2.cvtColor(cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if gray.mean() < TOO_DARK:
        return "dark"
    if back_light(image):
        return "back"
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8)      # ลบจุดรบกวนก่อน ไม่งั้นนับเป็นขอบ
    edge = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    contrast = np.percentile(gray, 99) - np.percentile(gray, 1) + 10
    return "blur" if np.percentile(edge, 99) / contrast < TOO_BLUR else ""


def no_double(parts):
    """ของชิ้นเดียวแต่โมเดลตอบทั้ง MOSFET และ IGBT พอรวมชื่อแล้วจะซ้ำ เก็บอันที่มั่นใจกว่า"""
    keep = []
    for p in parts:
        a = p["box"]
        for k in keep:
            b = k["box"]
            both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if k["name"] == p["name"] and both > 0.7 * small:
                break
        else:
            keep.append(p)
    return keep


def in_order(work, *args):
    """ให้งานของโมเดลอื่นเข้าคิวเดียวกัน ไม่แย่งเครื่องกัน"""
    return one_worker.submit(work, *args).result()


def look_close(image, small=False):
    """ทุกโมเดลดูภาพเดียวกันหลายมุม แล้วรวมผล"""
    H, W = image.shape[:2]
    pictures = []
    for edge, size, flip in VIEWS:
        cut = image[int(edge * H):max(1, int((edge + size) * H)), int(edge * W):max(1, int((edge + size) * W))]
        pictures.append(cv2.flip(cut, 1) if flip else cut)
    table = (255 * (np.arange(256) / 255) ** BRIGHTER).astype(np.uint8)
    bright = [cv2.LUT(p, table) for p in pictures] if back_light(image) else pictures
    parts = vote([(use, view, picture) for use, some in zip(close_models, (pictures, bright)) for view, picture in zip(VIEWS, some)], CLOSE_CONF)
    pots, caps = [vote([(use, VIEWS[0], pictures[0]), (use, VIEWS[2], bright[2])], CLOSE_CONF) for use in (new_model, small_model if small else cd_model)]
    return find_resistor(image, ask_expert(parts, pots, caps))


def ask_expert(parts, pots, caps):
    """ของที่มีผู้เชี่ยวชาญ ให้เชื่อผู้เชี่ยวชาญ (pots = R ปรับค่าได้กับ LDR, caps = C ไดโอด DHT) คะแนนไม่ถึงให้ถือว่าไม่มั่นใจ จะได้ถามคนแทนการเดา"""
    low = CLOSE_SURE - 0.01
    pots, caps = [p for p in pots if p["name"] in NEW_KINDS], [c for c in caps if c["name"] in CD_KINDS]
    out = []
    for c in caps:
        p, old = same_place(pots, c), same_place(parts, c)
        if p:           # เห็นไม่ตรงกัน ต้องชนะชัดๆ ถึงจะเชื่อ
            pots.remove(p)
            if c["conf"] >= CD_SURE and c["conf"] > p["conf"]:
                out.append(c)
            else:
                out.append(p if p["conf"] >= NEW_SURE and c["conf"] < CLOSE_SURE else {**p, "conf": min(p["conf"], low)})
        elif old and old["name"] == c["name"] and (old["conf"] + c["conf"] >= AGREE or old["conf"] >= OLD_SURE):      # 2 ฝ่ายตอบเหมือนกัน
            out.append({**c, "conf": max(old["conf"], c["conf"], CLOSE_SURE)})
        else:
            out.append(c if c["conf"] >= CD_SURE else {**c, "conf": min(c["conf"], low)})
    out += [p if p["conf"] >= NEW_SURE else {**p, "conf": min(p["conf"], low)} for p in pots]
    for p in parts:
        if not same_place(out, p):
            doubt = p["name"] in NEW_KINDS or p["name"] in CD_KINDS and p["conf"] < OLD_SURE
            out.append({**p, "conf": min(p["conf"], low)} if doubt else p)
    return out


def same_place(parts, one):
    """ของในรายการที่อยู่ตำแหน่งเดียวกับชิ้นนี้"""
    return next((p for p in parts if overlap(p["box"], one["box"]) > 0.45), None)


def vote(looks, least):
    """looks = [(โมเดล, มุม, ภาพ)] เฉลี่ยคะแนนทุกครั้งที่ดู กรอบที่ทับกันคือของชิ้นเดียว เลือกชื่อที่คะแนนสูงสุด คืนของที่คะแนนถึง least"""
    boxes = []
    for number, (use, (edge, size, flip), picture) in enumerate(looks):
        result = use.predict(picture, imgsz=CLOSE_SIZE, conf=0.05, verbose=False)[0]
        for (x1, y1, x2, y2), conf, kind in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
            if flip:
                x1, x2 = 1 - x2, 1 - x1
            name = result.names[int(kind)]
            boxes.append((conf, number, GROUP.get(name, name), [edge + v * size for v in (x1, y1, x2, y2)]))
    items = []          # (กรอบ, {ชื่อ: {มุม: คะแนน}})
    for conf, number, name, box in sorted(boxes, key=lambda b: -b[0]):
        item = next((i for i in items if overlap(i[0], box) > 0.45), None)
        if item is None:
            item = (box, defaultdict(dict))
            items.append(item)
        item[1][name][number] = max(conf, item[1][name].get(number, 0))
    parts = []
    for box, names in items:
        scores = {name: sum(s.values()) / len(looks) for name, s in names.items()}
        name = max(scores, key=scores.get)
        if scores[name] >= least:
            parts.append({"name": name, "conf": round(scores[name], 3), "box": [round(v, 4) for v in box]})
    return parts


def overlap(a, b):
    """กรอบสองอันทับกันกี่ส่วน (0 ถึง 1)"""
    both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


def cut_off(part):
    """ของตัวเล็กที่ล้นขอบกรอบ เห็นไม่ครบตัว เช่น ทรานซิสเตอร์ที่ขาหลุดกรอบ ดูเหมือนไอซี จึงยังไม่ควรเชื่อ"""
    b = part["box"]
    return part["name"] in WHOLE and (min(b) < 0.015 or max(b) > 0.985)


def find_resistor(image, parts):
    """R กับไดโอดตัวเล็กรูปทรงเหมือนกัน แต่ R มีหลายแถบสี จึงให้ตัวอ่านแถบสีช่วยตัดสิน"""
    for p in parts:
        doubt = p["name"] == "Diode" or p["name"] in ("Resistor", "Zener-Diode") and p["conf"] < CLOSE_SURE
        if doubt and bands.model is not None and len(bands.read(image, p["box"])) >= R_BANDS:
            p.update(name="Resistor", conf=max(p["conf"], CLOSE_SURE))
    return parts


def slices(image):
    """แบ่งภาพเป็นช่องซ้อนกัน 2 ขนาด คืน [(x, y, ด้าน)]"""
    H, W = image.shape[:2]
    out = []
    for share in (1, 0.5):
        size = int(min(H, W) * share)
        rows, columns = [[round(i * (long - size) / max(1, n - 1)) for i in range(n)] for long in (H, W) for n in [int(np.ceil((long - size) / (size * 0.75))) + 1]]
        out += [(x, y, size) for y in rows for x in columns]
    return out


def find_spots(image):
    """หาว่ามีของอยู่ตรงไหนบ้าง ยังไม่สนใจว่าคืออะไร ของที่โดนขอบช่องตัดให้คะแนนน้อยลง คืนกรอบเป็นสัดส่วน 0-1"""
    H, W = image.shape[:2]
    found, cuts = [], slices(image)
    for (x, y, size), r in zip(cuts, close_models[0].predict([image[y:y + size, x:x + size] for x, y, size in cuts], imgsz=CLOSE_SIZE, conf=MANY_SPOT, verbose=False)):
        for (x1, y1, x2, y2), conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            near = size * 0.01
            cut = x1 < near and x > 0 or y1 < near and y > 0 or x2 > size - near and x + size < W or y2 > size - near and y + size < H
            found.append((conf * (0.4 if cut else 1), [(x + x1) / W, (y + y1) / H, (x + x2) / W, (y + y2) / H]))
    whole = model.predict(image, imgsz=IMAGE_SIZE * 2, conf=MANY_SPOT, verbose=False)[0]
    found += list(zip(whole.boxes.conf.tolist(), whole.boxes.xyxyn.tolist()))
    keep = []
    for _, box in sorted(found, key=lambda f: -f[0]):
        if not any(inside(box, k) > 0.6 for k in keep):
            keep.append(box)
    return keep


def look_near(image, spot):
    """ขยายดูรอบจุดเดียว คืนของที่อยู่ตรงจุดนั้น"""
    H, W = image.shape[:2]
    x1, y1, x2, y2 = spot[0] * W, spot[1] * H, spot[2] * W, spot[3] * H
    small = MANY_WIDE * max(x2 - x1, y2 - y1) < min(H, W)
    size = int(min(max(MANY_WIDE * max(x2 - x1, y2 - y1), 0.12 * min(H, W)), H, W))
    x, y = [int(max(0, min(long - size, middle - size / 2))) for long, middle in ((W, (x1 + x2) / 2), (H, (y1 + y2) / 2))]
    parts = [{**p, "box": [round(((y if i % 2 else x) + v * size) / (H if i % 2 else W), 4) for i, v in enumerate(p["box"])]} for p in look_close(image[y:y + size, x:x + size], small)]
    return [p for p in parts if overlap(p["box"], spot) > 0.2]


def look_many(image):
    """ของหลายชิ้นในภาพเดียว ถ่ายระยะปกติ: หาว่ามีของตรงไหน แล้วขยายดูทีละชิ้นเอง (แนวคิดแบ่งช่องจาก SAHI arXiv 2202.06934)"""
    sure = [p for p in whole_picture(image) if p["conf"] >= MANY_OLD]
    parts = []
    for spot in [s for s in find_spots(image) if all(overlap(s, p["box"]) < 0.35 for p in sure)][:MANY_MOST]:
        near = look_near(image, spot)
        if near:
            parts.append(max(near, key=lambda p: p["conf"]))
    keep = sure
    for p in sorted(parts, key=lambda p: -p["conf"]):
        if not same_place(keep, p):
            keep.append(p)
    return keep


def whole_picture(image):
    """ดูทั้งภาพครั้งเดียว เร็ว แต่ของชิ้นเล็กมองไม่ค่อยเห็น"""
    result = model.predict(image, imgsz=IMAGE_SIZE, conf=MIN_CONF, verbose=False)[0]
    return [{"name": GROUP.get(result.names[int(kind)], result.names[int(kind)]), "conf": round(conf, 3), "box": [round(v, 4) for v in box]}
            for box, conf, kind in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())]


def inside(a, b):
    """ส่วนที่ทับกัน เทียบกับกรอบที่เล็กกว่า"""
    both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return both / max(1e-9, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def find_parts(image, close=False, many=False):
    """คืนรายการของที่เจอ กับเวลาที่ใช้ (ms) ตำแหน่งกรอบเป็นสัดส่วน 0-1 ของภาพ  close = ภาพจากกรอบเล็ง  many = ซูมดูทีละชิ้น (ช้า ใช้กับภาพนิ่ง)"""
    start = time.perf_counter()
    parts = in_order(look_close if close else look_many if many else whole_picture, image)
    parts.sort(key=lambda p: -p["conf"])
    return no_double(parts), round((time.perf_counter() - start) * 1000)
