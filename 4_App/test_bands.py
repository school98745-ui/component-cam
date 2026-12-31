"""ทดสอบตัวจำค่า R ข้ามภาพ   วิธีใช้: python test_bands.py"""
import bands

CLEAR = [{"brown": 0.9}, {"black": 0.9}, {"red": 0.9}, {"gold": 0.9}]
OTHER = [{"red": 0.9}, {"red": 0.9}, {"brown": 0.9}, {"gold": 0.9}]


def run(*frames, swap=True):
    """swap = สลับภาพเดิมกับภาพที่แก้แสงแล้วเหมือนตอนใช้จริง"""
    reader = bands.Reader()
    for f in frames:
        reader.fixed = swap and not reader.fixed
        text = reader.update(f)
    return text


tests = {
    "ภาพเดียวยังไม่มั่นใจ": (run(CLEAR)[1], False),
    "ตรงกัน 4 ภาพ มั่นใจ": (run(*[CLEAR] * 4), ("1 kΩ ±5% (น้ำตาล ดำ แดง ทอง)", True)),
    "สลับไปมา ไม่มั่นใจ": (run(CLEAR, OTHER, CLEAR, OTHER, CLEAR)[1], False),
    "ภาพเดิมกับภาพแก้แสงอ่านไม่ตรงกัน ไม่มั่นใจ": (run(*[CLEAR, OTHER] * 4)[1], False),
    "ตรงกันแต่มาจากวิธีเดียว ไม่มั่นใจ": (run(*[CLEAR] * 8, swap=False)[1], False),
    "เห็นไม่ครบแถบ บอกว่าอ่านไม่ได้": ("ยังอ่านแถบสีไม่ได้" in run(CLEAR[:3])[0], True),
    "ไม่มี R ไม่บอกอะไร": (run(None), ("", False)),
    "เอา R ออก ลืมค่าเก่า": (run(*[CLEAR] * 5, *[None] * bands.LOOK_BACK, CLEAR)[1], False),
}
bad = 0
for name, (got, want) in tests.items():
    print("ผ่าน " if got == want else "ไม่ผ่าน", name, "" if got == want else f"ได้ {got}")
    bad += got != want
print(f"ผ่าน {len(tests) - bad}/{len(tests)}")
raise SystemExit(bad > 0)
