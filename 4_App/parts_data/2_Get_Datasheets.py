"""
โหลดดาต้าชีตตามลิงก์ใน parts_table.json เก็บเป็น PDF ในเครื่อง โหลดทีละไฟล์ต่อเว็บ จะได้ไม่รบกวนเว็บเขา
ไฟล์ที่มีแล้วจะข้าม ไฟล์ที่ไม่ใช่ PDF จริงจะไม่เก็บ

วิธีใช้: python -I 2_Get_Datasheets.py
"""
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

TABLE = "../parts_table.json"
OUT = "D:/deep pro/Datasheets/pdf"
MAX_MB = 25
WAIT = 25           # รอแต่ละไฟล์กี่วินาที
SKIP = ["microchip.com", "nexperia.com", "analog.com", "maximintegrated.com", "intersil.com", "silabs.com", "ftdichip.com",
        "unisonic.com", "soselectronic.cz", "toshiba", "irf.com", "akizukidenshi.com", "st.com"]   # เว็บที่ไม่ให้โปรแกรมโหลด

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================


def file_name(url):
    """ลิงก์เดียวกันใช้ไฟล์เดียวกัน"""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", re.sub(r"^https?://(www\.)?", "", url))[-90:].removesuffix(".pdf").removesuffix(".PDF") + ".pdf"


def choose(part):
    """ใช้ลิงก์แรกถ้าโหลดไว้แล้ว ไม่งั้นใช้ลิงก์สำรอง"""
    first = part.get("datasheet", "")
    if part.get("datasheet_2") and not os.path.exists(f"{OUT}/{file_name(first)}"):
        return part["datasheet_2"]
    return first


def get_all(urls):
    """โหลดของเว็บเดียวกันทีละไฟล์"""
    result = {}
    for url in urls:
        path = f"{OUT}/{file_name(url)}"
        if os.path.exists(path):
            result[url] = "ok"
            continue
        if any(w in urlparse(url).netloc for w in SKIP):
            result[url] = "เว็บไม่ให้โปรแกรมโหลด"
            continue
        try:
            request = urllib.request.Request(url.replace("http://", "https://", 1), headers={"User-Agent": "component-cam/0.1"})
            with urllib.request.urlopen(request, timeout=WAIT) as r:
                data = r.read(MAX_MB * 1_000_000 + 1)
            if not data[:1024].lstrip().startswith(b"%PDF") or b"%%EOF" not in data[-4096:]:
                result[url] = "ไม่ใช่ PDF หรือโหลดไม่ครบ"
            else:
                with open(path, "wb") as f:
                    f.write(data)
                result[url] = "ok"
        except Exception as e:
            result[url] = str(e)[:60]
        time.sleep(0.5)
    return result


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(TABLE, encoding="utf-8") as f:
        table = json.load(f)
    sites = defaultdict(list)
    for url in sorted({choose(p) for p in table.values() if choose(p).startswith("http")}):
        sites[urlparse(url).netloc.removeprefix("www.")].append(url)
    result = {}
    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(get_all, sites.values()):
            result.update(part)
    for part in table.values():
        url = choose(part)
        part["file"] = file_name(url) if result.get(url) == "ok" else ""
    with open(TABLE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(table, f, ensure_ascii=False, indent=1)
    size = sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT)) / 1e6
    print(f"โหลดได้ {sum(v == 'ok' for v in result.values())}/{len(result)} ไฟล์ {size:.0f} MB มีดาต้าชีต {sum(bool(p['file']) for p in table.values())}/{len(table)} เบอร์")
    for url, why in result.items():
        if why != "ok":
            print(why, url)


if __name__ == "__main__":
    main()
