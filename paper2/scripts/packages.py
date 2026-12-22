"""Đọc các gói kết quả đã khoá của bài 2. Chỉ đọc; không tính lại, không ghi vào gói."""
import csv
import hashlib
import io
import os
import zipfile
from pathlib import Path

DEFAULT_ZIPS = os.environ.get("PAPER2_ZIPS", r"D:\KLTN\31_Ket-qua-zip")
PREFIX = "results/survey_v2/"

# SHA-256 của các gói đã khoá; sai mã băm thì dừng.
PACKAGES = {
    "rq2_mvp_1b7c021": "861179bc6b52",
    "rq2_r_all_7f097da": "10e5e52e5302",
    "rq4_h4b_noihc_d74b8c0": "d35d4b796b72",
    "qd182_d3_shuffled_c36c8c7": "5a154374f313",
    "w6_mvp_20_089965f": "aceb1b07631d",
    "rq2_rq4_all_43b36e9": "120242c8d8d8",
    "w6_tables_089965f": "98233d4afbb9",
}


def open_package(name, root=DEFAULT_ZIPS):
    path = Path(root) / f"{name}_results.zip"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if not h.hexdigest().startswith(PACKAGES[name]):
        raise SystemExit(f"{path}: SHA-256 {h.hexdigest()[:12]} khác bản đã khoá {PACKAGES[name]}")
    return zipfile.ZipFile(path), h.hexdigest()


def rows(zf, member):
    with zf.open(member) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, "utf-8-sig")))
