"""
หาว่าในดาต้าชีตแต่ละไฟล์ ตารางขีดจำกัด (Absolute Maximum Ratings) อยู่หน้าไหน
แชทจะได้พาไปเปิดถูกหน้า สำหรับเบอร์ที่เรายังไม่ได้สรุปไว้ใน parts_notes.json

วิธีใช้: python 3_Find_Limits.py     ต้องมี: pip install pymupdf
"""
import glob
import json
import os
import re

import pymupdf

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

SHEETS = "D:/deep pro/Datasheets/pdf"
OUT = "../limit_pages.json"
MAX_PAGE = 60       # ดูแค่กี่หน้าแรก

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

TITLE = r"absolute[\s-]+maximum|maximum\s+ratings?\b|limiting\s+values"


def find_page(path):
    """คืนเลขหน้า หรือ 0 ถ้าไม่เจอ (ไฟล์ที่เป็นภาพสแกนจะหาไม่เจอ)"""
    with pymupdf.open(path) as pdf:
        for number in range(min(len(pdf), MAX_PAGE)):
            text = pdf[number].get_text().lower()
            if re.search(TITLE, text) and not re.search(r"\.{8}|\. \. \. \.", text):      # ข้ามหน้าสารบัญ
                return number + 1
    return 0


if __name__ == "__main__":
    pages = {os.path.basename(p): find_page(p) for p in sorted(glob.glob(SHEETS + "/*.pdf"))}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({name: page for name, page in pages.items() if page}, f, ensure_ascii=False, indent=1)
    print(f"เจอ {sum(p > 0 for p in pages.values())}/{len(pages)} ไฟล์")
