"""Nhật ký mốc thời gian cho Bảng S4 của Additional file 3 (phiếu bổ sung 27/12/2026).

Không gõ giờ bằng tay:
- "script uploaded" là giờ push sớm nhất có chứa commit của script, đọc từ lịch sử Activity của GitHub (tệp --activity, cột repo, timestamp,
  activity_type, ref, after). Không có thì dùng giờ commit và ghi "commit" ở cột nguồn.
- "results opened" là results_opened_at_utc trong config.json của gói đầu tiên; riêng dòng 1 và 2 là started_at sớm nhất trên cohort GEO.

Dòng sai thứ tự thì giữ nguyên số và phải có lý do trong ORDER_REASON, nếu không script dừng.

    python scripts/make_analysis_log.py --activity activity.csv --packages <thư mục gói> --e-packages <thư mục gói E> --out <thư mục ra>

Đầu ra: nhat-ky-moc-thoi-gian.csv và nhat-ky-moc-thoi-gian_config.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FORMAT = "%Y-%m-%d %H:%M:%S"
COLUMNS = ["dong", "buoc_trong_bang_s4", "script", "commit", "script_uploaded_utc", "nguon_uploaded", "results_opened_utc", "nguon_opened", "ghi_chu"]
AFTER = "Mô tả; đặt ra sau khi đã xem kết quả chính."
# opened: (gói, thư mục bảng); started: (gói, thư mục thí nghiệm); gói bắt đầu bằng "E:" nằm trong --e-packages
ROWS = [
    {"dong": "1", "step": "Comparators on the target cohorts", "script": "run_survey_e1b_learning_curve.py; run_survey_e7_transfer_naive.py",
     "commit": "9b2d6a5", "started": ("fewshot_e1b_results.zip", "E1b"),
     "note": "Mốc thứ hai là lúc bắt đầu chạy. Đây là lần chạy run_survey_e1b_learning_curve.py; run_survey_e7_transfer_naive.py bắt đầu cùng ngày, "
             "lúc {e7_started}, cùng commit. Hai script được đẩy lên kho cũ RNA-Seq-FS-Survey, trước khi có kho CN-23520899-LuanNT (2026-11-05). "
             "Riêng SVM-RFE được chạy lại sau đó (commit 6ea47e8), các phương pháp khác giữ số của lần này. Hai chữ ký đã công bố được thêm ngày "
             "2026-11-02 (commit d870008). Các lần chạy thử 26-28/10 không dùng trong bài."},
    {"dong": "2", "step": "Source-weighted selection on the target cohorts", "script": "run_rq2_mvp.py", "commit": "1b7c021",
     "started": ("rq2_mvp_1b7c021_results.zip", "RQ2_mvp"),
     "note": "Mốc thứ hai là lúc bắt đầu chạy. Lần chạy đầu tiên của phương pháp trên cohort GEO, không có lần chạy thử hay chạy dở nào trước đó "
             "(khớp câu trả lời D4). Trước đó phương pháp chỉ chạy trên dữ liệu giả và, ngày 2026-11-05, hai lần trên TCGA."},
    {"dong": "3", "step": "H1, H2 and H4", "script": "make_rq2_tables.py", "commit": "498e665", "opened": ("rq2_tables_198b840_results.zip", "RQ2_tables"),
     "note": "Lần đầu mở kết quả của phương pháp trên cohort GEO."},
    {"dong": "4", "step": "Comparison with ptLasso and Trans-GLM", "script": "make_rq2_tables.py", "commit": "2b971e8",
     "opened": ("rq2_tables_2b971e8_results.zip", "RQ2_tables"),
     "note": "Phiên bản đầu tiên của script có hai phương pháp này; viết sau khi đã mở H1, H2 và H4."},
    {"dong": "5", "step": "H3 and H5, variants of gamma, removal of the marker genes", "script": "make_rq4_tables.py", "commit": "e5a9fb4",
     "opened": ("rq4_tables_e5a9fb4_results.zip", "RQ4_tables"),
     "note": "Sai số chuẩn của hiệu độ ổn định đặt ra trong commit này, sau kế hoạch và trước khi mở kết quả độ ổn định."},
    {"dong": "6", "step": "Decomposition of the gain, true against permuted labels", "script": "make_qd97_tables.py", "commit": "78749f9",
     "opened": ("rq2_qd97_tables_78749f9_results.zip", "RQ2_qd97_tables"),
     "note": "Phân rã theo không gian gen và trọng số, và kết quả nhãn hoán vị so với target-only, đã có trong đầu ra của make_rq4_tables.py, mở ở dòng 5 "
             "(2026-11-10 03:27:40). Phần mới ở dòng này là nhãn thật trừ nhãn hoán vị và phần bổ sung của phân rã. " + AFTER},
    {"dong": "7", "step": "Overlap of panels, variant with gamma = 0 and permuted labels", "script": "make_qd126_tables.py", "commit": "7eae081",
     "opened": ("rq2_qd126_tables_7eae081_results.zip", "RQ2_qd126_tables"),
     "note": "Ngoại lệ 2026-11-11, khoảng 09:50 UTC: một lệnh kiểm số dòng in cả tỉ lệ chọn gamma = 0 dưới nhãn hoán vị, trước khi có script này. "
             "Lúc đó chưa tính hiệu AUROC nào. " + AFTER},
    {"dong": "8", "step": "Simple transfer with permuted labels", "script": "make_qd182_tables.py", "commit": "efe04e9",
     "opened": ("rq2_qd182_tables_efe04e9_results.zip", "RQ2_qd182_tables"), "note": AFTER},
    {"dong": "9", "step": "20 splits", "script": "make_w6_tables.py", "commit": "089965f", "opened": ("w6_tables_089965f_results.zip", "W6_tables"),
     "note": "Phân tích độ nhạy. " + AFTER},
    {"dong": "E1", "step": "GSE42127 against simple transfer", "script": "make_e1_tables.py", "commit": "27d999d",
     "opened": ("E:e1_tables_27d999d_results.zip", "E1_tables"), "note": AFTER},
    {"dong": "E2", "step": "Exact Wilcoxon test with ties, 20 splits", "script": "make_w6_tables.py", "commit": "e8da3d2",
     "opened": ("E:e2_w6_tables_bc1250d_results.zip", "E2_W6_tables"),
     "note": "Tính lại giá trị p của kết quả đã mở ở dòng 9; không nhãn nào đổi. " + AFTER},
    {"dong": "E3", "step": "Permuted labels, paired differences against simple transfer", "script": "make_e3_tables.py", "commit": "27d999d",
     "opened": ("E:e3_tables_27d999d_results.zip", "E3_tables"), "note": AFTER},
    {"dong": "E7", "step": "Stability of ptLasso and Trans-GLM", "script": "make_stability_published_tables.py", "commit": "e8da3d2",
     "opened": ("E:stability_published_bc1250d_results.zip", "stability_published"),
     "note": "Người chạy đã đọc các số do đội viết tính (mục 4 của phiếu) trước lần chạy này. " + AFTER},
    {"dong": "E8", "step": "Source labelled by sex", "script": "make_e8_tables.py", "commit": "bc1250d",
     "opened": ("E:e8_tables_bc1250d_results.zip", "RQ2_e8_tables"),
     "note": "Trước khi push, script được chạy thử trên kết quả nhãn hoán vị đã biết, không phải trên kết quả nhãn giới tính. " + AFTER},
]
CLOCK = ("Sai thứ tự {gap} giây do lệch đồng hồ: giờ push lấy theo GitHub, giờ mở lấy theo máy chạy. Nhật ký git của chính máy đó ghi push xong lúc {local}, "
         "trước khi mở. Ở mọi lần push còn cả hai nhật ký, GitHub ghi muộn hơn máy này 5-11 giây.")
ORDER_REASON = {"4": (CLOCK, "2026-11-09 07:47:24"), "E3": (CLOCK, "2026-12-27 05:13:38")}


def _t(s: str) -> datetime:
    return datetime.strptime(s, FORMAT)


def check_order(rows: list[dict], reasons: dict) -> None:
    for r in rows:
        late = _t(r["results_opened_utc"]) <= _t(r["script_uploaded_utc"])
        if late and r["dong"] not in reasons:
            raise SystemExit(f"dòng {r['dong']}: kết quả mở {r['results_opened_utc']}, script lên kho {r['script_uploaded_utc']}, chưa có lý do")
        if not late and r["dong"] in reasons:
            raise SystemExit(f"dòng {r['dong']}: đúng thứ tự nhưng lại có lý do sai thứ tự")


def is_ancestor(commit: str, after: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", commit, after], cwd=REPO, capture_output=True).returncode == 0


def first_push(commit: str, activity: list[tuple], ancestor=is_ancestor):
    """Dòng Activity sớm nhất mà `after` là commit hoặc hậu duệ của nó."""
    return next((r for r in sorted(activity, key=lambda r: r[1]) if set(r[4]) != {"0"} and ancestor(commit, r[4])), None)


def commit_time(commit: str) -> str:
    t = subprocess.run(["git", "show", "-s", "--format=%ct", commit], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    return datetime.fromtimestamp(int(t), timezone.utc).strftime(FORMAT)


def _find(obj, key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, str):
                yield v
            else:
                yield from _find(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from _find(v, key)


def read_time(path: Path, folder: str, key: str) -> str:
    """Giá trị sớm nhất của `key` trong các config.json của thư mục bảng (opened) hoặc của các cohort GEO (started)."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith("/config.json") and (f"/{folder}/config.json" in n or f"/{folder}/gse" in n)]
        found = [v for n in names for v in _find(json.loads(z.read(n)), key)]
    if not found:
        raise SystemExit(f"{path.name}: không có {key} trong {folder}")
    return min(v.removesuffix(" UTC").removesuffix("+00:00").replace("T", " ") for v in found)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--activity", type=Path, required=True)
    ap.add_argument("--packages", type=Path, required=True)
    ap.add_argument("--e-packages", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    with args.activity.open(encoding="utf-8", newline="") as f:
        activity = [(r["repo"], r["timestamp"], r["activity_type"], r["ref"], r["after"]) for r in csv.DictReader(f)]
    used = {args.activity.name: hashlib.sha256(args.activity.read_bytes()).hexdigest()}

    def package(name: str) -> Path:
        path = args.e_packages / name[2:] if name.startswith("E:") else args.packages / name
        used[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    rows = []
    for r in ROWS:
        hit = first_push(r["commit"], activity)
        uploaded = hit[1].replace("T", " ").removesuffix("Z") if hit else commit_time(r["commit"])
        source = f"GitHub Activity, {hit[0]}, {hit[2]}, {hit[3].removeprefix('refs/heads/')}, {hit[4][:7]}" if hit else "commit"
        name, folder = r.get("opened") or r["started"]
        key = "results_opened_at_utc" if "opened" in r else "started_at"
        opened = read_time(package(name), folder, key)
        note = r["note"]
        if r["dong"] == "1":
            note = note.format(e7_started=read_time(package("e7_results.zip"), "E7", "started_at"))
        if r["dong"] in ORDER_REASON:
            text, local = ORDER_REASON[r["dong"]]
            note = text.format(gap=int((_t(uploaded) - _t(opened)).total_seconds()), local=local) + " " + note
        rows.append(dict(zip(COLUMNS, [r["dong"], r["step"], r["script"], r["commit"], uploaded, source, opened,
                                       f"{key}, {name.removeprefix('E:')}, {folder}", note])))
    check_order(rows, ORDER_REASON)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "nhat-ky-moc-thoi-gian.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    (args.out / "nhat-ky-moc-thoi-gian_config.json").write_text(json.dumps({"commit_hash": head, "input_sha256": used}, indent=1), encoding="utf-8")
    for r in rows:
        print(r["dong"].ljust(3), r["commit"], r["script_uploaded_utc"], r["results_opened_utc"], "SAI THỨ TỰ, có lý do" if r["dong"] in ORDER_REASON else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
