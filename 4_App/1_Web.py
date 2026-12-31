"""
หน้าเว็บกล้อง AI ดูอุปกรณ์อิเล็กทรอนิกส์

วิธีใช้: python 1_Web.py  แล้วหน้าเว็บจะเปิดขึ้นมาเอง กด "เปิดกล้อง"

    /         หน้าเว็บ
    /labs     รายการแล็บ และชื่อไทยของอุปกรณ์
    /detect   รับภาพ 1 รูป ส่งกลับว่าเจออะไรบ้าง
              ภาพสดส่ง X-Live มาด้วย จะตรวจคำตอบจากหลายภาพ (checker.py)
              ตอนนี้ภาพมาจากกล้องโน้ตบุ๊ก วันหลังให้กล้อง ESP32 ส่งมาที่เดียวกันนี้ได้
    /hand/    ตัวหามือ ทำงานในเบราว์เซอร์ ไม่ต้องต่อเน็ต
    /sheet/   ดาต้าชีตที่โหลดไว้ เปิดได้เฉพาะไฟล์ที่อยู่ในตาราง
    /chat     รับคำถามกับผลตรวจบนจอ ให้ AI ในเครื่องตอบ (chat.py)

    /save     เก็บรูปไว้สอนโมเดล เฉพาะตอนกดปุ่ม "เก็บรูปสอน" เท่านั้น

นอกจากปุ่มนั้น ภาพใช้แล้วทิ้ง ไม่บันทึกลงเครื่อง และไม่ส่งออกอินเทอร์เน็ต
"""
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import bands
import chat
import checker
import detector
import each
import fill
import ohm
import parts

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

PORT = 8010
MAX_IMAGE = 8_000_000   # รับภาพใหญ่สุดกี่ไบต์
PAGE = "web/index.html"
SAVE_DIR = "D:/deep pro/Datasets/own_photos"        # รูปที่เก็บไว้สอน อยู่ในเครื่องนี้เท่านั้น
SAVE_MAX = 50           # เก็บรอบละกี่รูป
HAND = {"vision_bundle.mjs": "text/javascript", "vision_wasm_internal.js": "text/javascript",      # ตัวหามือของ MediaPipe
        "vision_wasm_internal.wasm": "application/wasm", "hand_landmarker.task": "application/octet-stream"}

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


cameras = {}        # กล้องแต่ละตัวมีตัวตรวจของตัวเอง
readers = {}        # และมีตัวจำค่า R ของตัวเอง
MAX_CAMERAS = 10    # เปิดกล้องใหม่เกินนี้ ลืมตัวเก่าสุด
one_at_a_time = threading.Lock()


def check(camera, seen, close=False):
    """ตรวจคำตอบ แล้วใส่ชื่อไทยให้หน้าเว็บ"""
    if not camera:
        result = checker.check_photo(seen, detector.CLOSE_SURE if close else checker.SURE_CONF)
    else:
        with one_at_a_time:
            if camera not in cameras:
                while len(cameras) >= MAX_CAMERAS:
                    old = next(iter(cameras))
                    cameras.pop(old), readers.pop(old, None)
                cameras[camera] = checker.Checker(detector.CLOSE_SURE if close else checker.SURE_CONF)
            result = cameras[camera].update(seen)
    return [{**p, "thai": detector.THAI.get(p["name"], p["name"])} for p in result]


def read_ohm(camera, image, seen):
    """อ่านแถบสีของ R ตัวที่ชัดที่สุด คืน (ข้อความ, มั่นใจไหม)"""
    if not camera or bands.model is None:
        return "", False
    some = [p for p in seen if p["name"] == "Resistor"]
    with one_at_a_time:
        reader = readers.setdefault(camera, bands.Reader())
    colors = detector.in_order(reader.look, image, max(some, key=lambda p: p["conf"])["box"]) if some else None
    with one_at_a_time:
        return reader.update(colors)


def move_box(box, zoom):
    """ตำแหน่งในภาพที่ซูม แปลงเป็นตำแหน่งในกรอบเล็งปกติ ของชิ้นเดิมจะได้อยู่ที่เดิมแม้ซูมเปลี่ยน"""
    x, y, size = zoom
    return [round(v * size + (y if i % 2 else x), 4) for i, v in enumerate(box)]


def save(kind, piece, number, body):
    """เก็บรูปไว้สอน แยกโฟลเดอร์ตามชนิดและรอบที่ถ่าย รอบเดียวกันคือของชิ้นเดียวกัน ตอนแบ่ง train/test จะได้ไม่ปนกัน"""
    if kind not in detector.THAI and kind != "nothing" or not re.fullmatch(r"\d{13}", piece) or not 1 <= number <= SAVE_MAX:
        return False
    folder = f"{SAVE_DIR}/{kind}/{piece}"
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/{number:03d}.jpg", "wb") as f:
        f.write(body)
    return True


def answer(data):
    """รับคำถามจากหน้าเว็บ ใช้เฉพาะชื่ออุปกรณ์ที่เรารู้จัก"""
    question = str(data["question"]).strip()[:chat.MAX_QUESTION]
    seen = [(n, s, int(c)) for n, s, c in data["seen"] if n in detector.THAI and s in ("sure", "unsure", "looking")]
    found = {n: int(c) for n, c in data["found"].items() if n in detector.THAI}
    # บอกสี ค่า หรือเบอร์มาไม่ครบ ถามต่อก่อน
    before = str(data.get("before", ""))[:80]
    before = before if re.fullmatch(r"color:(?:(?:%s) ?){1,6}|(?:value|count|cap):\d+(?:\.\d+)?(?:e[+]?\d+)?|name:[A-Z0-9]{2,6}" % "|".join(ohm.COLORS), before) else ""
    question, text, told, before = fill.fill(question, before, any(n == "Resistor" for n, s, c in seen), chat.cap_kind(seen))
    if text:
        return {"answer": text, "source": "ask" if before else "told", "sheets": [], "number": [], "told": told, "before": before}
    lab = checker.load_labs().get(data["lab"], {"parts": {}, "values": []})
    text, source, sheets = chat.reply(question, seen, lab["parts"], found, lab["values"] + lab.get("also", []), lab.get("how", ""), str(data.get("last", "")), str(data.get("ohm", ""))[:200], str(data.get("told", ""))[:50])
    clean = chat.typo.clean(question)
    told_r = ohm.told(clean) or (ohm.pot(clean, bool(chat.ask_code(seen))) or ("", ""))[1]      # ค่า R ที่คุณบอก เอาขึ้นจอ
    number = parts.numbers_asked(question)[0][-1:]      # จำเบอร์ล่าสุดไว้ใช้กับคำถามต่อไป
    return {"answer": text, "source": source, "sheets": sheets, "number": number, "told": told_r, "before": ""}


class Web(BaseHTTPRequestHandler):
    def reply(self, code, data, kind="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            with open(PAGE, "rb") as f:
                self.reply(200, f.read(), "text/html; charset=utf-8")
        elif self.path.startswith("/sheet/") and self.path[7:] in parts.FILES:
            try:
                with open(f"{parts.SHEETS}/{self.path[7:]}", "rb") as f:
                    self.reply(200, f.read(), "application/pdf")
            except OSError:
                self.reply(404, {"error": "ไม่มีไฟล์นี้ในเครื่อง"})
        elif self.path.startswith("/hand/") and self.path[6:] in HAND:
            with open(f"web/hand/{self.path[6:]}", "rb") as f:
                self.reply(200, f.read(), HAND[self.path[6:]])
        elif self.path == "/labs":
            try:
                self.reply(200, {"labs": checker.load_labs(), "thai": detector.THAI, "ask": chat.ASK, "same": checker.SAME})
            except (OSError, ValueError):
                self.reply(500, {"error": "อ่าน labs.json ไม่ได้ ลองเช็กเครื่องหมายในไฟล์"})
        else:
            self.reply(404, {"error": "ไม่มีหน้านี้"})

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        # X-Camera กันเว็บอื่นแอบส่งภาพเข้ามา
        if self.path not in ("/detect", "/chat", "/save", "/values") or self.headers.get("X-Camera") != "1":
            self.close_connection = True
            return self.reply(404, {"error": "ไม่มีหน้านี้"})
        if not 0 < size <= MAX_IMAGE:
            self.close_connection = True
            return self.reply(413, {"error": "ภาพว่างหรือใหญ่เกินไป"})
        body = self.rfile.read(size)
        if self.path == "/chat":
            try:
                return self.reply(200, answer(json.loads(body)))
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.reply(400, {"error": "อ่านคำถามไม่ได้"})
        if self.path == "/values":       # กรอกค่าทีเดียวทุกตัว
            try:
                return self.reply(200, {"rows": each.read_all(json.loads(body)["rows"])})
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.reply(400, {"error": "อ่านค่าที่กรอกไม่ได้"})
        image = detector.read_image(body)
        if image is None:
            return self.reply(400, {"error": "เปิดภาพนี้ไม่ได้"})
        if self.path == "/save":
            number = self.headers.get("X-Number") or ""
            try:
                ok = save(self.headers.get("X-Kind"), self.headers.get("X-Piece") or "", int(number) if number.isdigit() else 0, body)
            except OSError:
                return self.reply(500, {"error": "บันทึกรูปไม่ได้ ลองเช็กไดรฟ์ D"})
            return self.reply(200 if ok else 400, {"ok": ok})
        close = self.headers.get("X-Close") == "1"
        try:
            zoom = [float(v) for v in (self.headers.get("X-Zoom") or "0,0,1").split(",")]
            x, y, size = zoom
        except ValueError:
            return self.reply(400, {"error": "ขนาดกรอบไม่ถูก"})
        many = self.headers.get("X-Many") == "1"      # ภาพนิ่ง ซูมดูทีละชิ้น
        seen, used = detector.find_parts(image, close, many)
        cut = close and any(detector.cut_off(p) for p in seen)
        if cut and self.headers.get("X-Widest") != "1":     # ยังขยายกรอบได้อีก รอดูให้ครบตัวก่อน
            seen = [p for p in seen if not detector.cut_off(p)]
        camera = (self.headers.get("X-Live") or "")[:40]
        text, sure = read_ohm(camera, image, seen)
        result = check(camera, [{**p, "box": move_box(p["box"], zoom)} for p in seen], close or many)
        if self.headers.get("X-Fill") == "1":        # รูปนิ่ง อ่านสีของ R ทุกตัวไว้ให้คนเทียบ
            for p in result:
                if p["name"] == "Resistor" and p["state"] == "sure" and bands.model is not None:
                    p["read"] = detector.in_order(bands.once, image, p["box"])
        self.reply(200, {"parts": result, "ms": used, "problem": detector.problem(image), "light": detector.middle_light(image), "cut": cut, "ohm": text, "ohm_sure": sure})

    def log_message(self, *args):
        pass    # ไม่ต้องพิมพ์ทุกภาพ


if __name__ == "__main__":
    import numpy as np
    print("กำลังเตรียมโมเดล...")
    detector.find_parts(np.zeros((320, 320, 3), np.uint8), close=True)
    detector.find_parts(np.zeros((480, 640, 3), np.uint8))   # ภาพแรกช้ากว่าปกติ ให้ลองก่อนเปิดเว็บ
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Web)
    print(f"เปิดแล้วที่ http://localhost:{PORT}  (กด Ctrl+C เพื่อปิด)")
    threading.Timer(0.5, webbrowser.open, [f"http://localhost:{PORT}"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("ปิดแล้ว")
