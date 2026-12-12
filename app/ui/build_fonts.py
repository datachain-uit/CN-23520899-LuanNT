"""Dựng font tự lưu cho giao diện (chạy một lần, cần mạng):  python app/ui/build_fonts.py

Tải từ kho google/fonts (SIL OFL), cố định trục của font biến thiên, cắt tập con (Latin + tiếng Việt; Inter chỉ Hy Lạp
và ký hiệu toán), ghi .ttf (matplotlib) và .woff (nhúng base64 vào CSS) vào app/ui/fonts, kèm OFL.txt và fonts.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
OUT = Path(__file__).resolve().parent / "fonts"

LATIN_VI = ([*range(0x20, 0x7F), *range(0xA0, 0x250), *range(0x300, 0x370), *range(0x1E00, 0x1F00),
             *range(0x2000, 0x2070), *range(0x20A0, 0x20C0), *range(0x2190, 0x2200), *range(0x2200, 0x2300)])
GREEK_MATH = [*range(0x370, 0x400), *range(0x2070, 0x20A0), *range(0x2200, 0x2300), 0xB1, 0xD7, 0xB7, 0x2212]

# (family, weight, tệp nguồn, toạ độ trục hoặc None, unicodes, thư mục OFL)
FONTS = [
    ("BeVietnamPro", 400, "bevietnampro/BeVietnamPro-Regular.ttf", None, LATIN_VI, "bevietnampro"),
    ("BeVietnamPro", 500, "bevietnampro/BeVietnamPro-Medium.ttf", None, LATIN_VI, "bevietnampro"),
    ("BeVietnamPro", 600, "bevietnampro/BeVietnamPro-SemiBold.ttf", None, LATIN_VI, "bevietnampro"),
    ("BeVietnamPro", 700, "bevietnampro/BeVietnamPro-Bold.ttf", None, LATIN_VI, "bevietnampro"),
    ("JetBrainsMono", 400, "jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf", {"wght": 400}, LATIN_VI, "jetbrainsmono"),
    ("JetBrainsMono", 500, "jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf", {"wght": 500}, LATIN_VI, "jetbrainsmono"),
    ("SourceSerif4", 600, "sourceserif4/SourceSerif4%5Bopsz,wght%5D.ttf", {"wght": 600, "opsz": 20}, LATIN_VI, "sourceserif4"),
    ("InterGreek", 400, "inter/Inter%5Bopsz,wght%5D.ttf", {"wght": 400, "opsz": 14}, GREEK_MATH, "inter"),
    ("InterGreek", 600, "inter/Inter%5Bopsz,wght%5D.ttf", {"wght": 600, "opsz": 14}, GREEK_MATH, "inter"),
]


def fetch(rel: str, cache: dict) -> bytes:
    if rel not in cache:
        with urllib.request.urlopen(BASE + rel, timeout=120) as r:
            cache[rel] = r.read()
    return cache[rel]


def build() -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    cache, records = {}, []
    for family, weight, rel, axes, unicodes, _ in FONTS:
        raw = fetch(rel, cache)
        font = TTFont(io.BytesIO(raw))
        if axes:
            font = instancer.instantiateVariableFont(font, axes)
        opts = subset.Options()
        opts.layout_features = ["*"]
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        sub = subset.Subsetter(opts)
        sub.populate(unicodes=unicodes)
        sub.subset(font)
        stem = f"{family}-{weight}"
        font.flavor = None
        font.save(OUT / f"{stem}.ttf")
        font.flavor = "woff"
        font.save(OUT / f"{stem}.woff")
        records.append({"family": family, "weight": weight, "ttf": f"{stem}.ttf", "woff": f"{stem}.woff",
                        "source_url": BASE + rel, "source_sha256": hashlib.sha256(raw).hexdigest()})
    licences = []
    for folder in dict.fromkeys(f[5] for f in FONTS):
        text = fetch(f"{folder}/OFL.txt", cache).decode("utf-8")
        licences.append(f"===== {folder} ({BASE}{folder}/OFL.txt) =====\n{text.strip()}\n")
    (OUT / "OFL.txt").write_text("\n".join(licences), encoding="utf-8", newline="\n")
    (OUT / "fonts.json").write_text(json.dumps({"files": records}, indent=1), encoding="utf-8", newline="\n")
    return records


if __name__ == "__main__":
    recs = build()
    total = sum((OUT / r["woff"]).stat().st_size for r in recs)
    for r in recs:
        print(r["woff"], (OUT / r["woff"]).stat().st_size)
    print(f"tổng woff: {total / 1024:.0f} KB")
