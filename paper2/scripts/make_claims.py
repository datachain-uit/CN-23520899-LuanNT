"""Sinh working/03_claims.md và working/claims_numbers.csv. Mọi số đọc thẳng từ gói bảng đã khoá.

    python paper2/scripts/make_claims.py [--zips <thư mục zip>]
"""
import argparse
import csv
from pathlib import Path

from packages import DEFAULT_ZIPS, open_package, rows

WORK = Path(__file__).resolve().parents[1] / "working"
S = "results/survey_v2/"
T, W = "rq2_rq4_all_43b36e9", "w6_tables_089965f"
POOLED = S + "RQ2_tables/rq2_pooled.csv"
CELLS = S + "RQ2_tables/rq2_cells.csv"
H2B = S + "RQ2_tables/rq2_h2b.csv"
H4A = S + "RQ4_tables/rq4_h4a_pooled.csv"
H4B = S + "RQ4_tables/rq4_h4b_pooled.csv"
DEC = S + "RQ2_qd97_tables/qd97a_decomposition_pooled.csv"
OVL = S + "RQ2_qd126_tables/qd126a_overlap_summary.csv"
FALL = S + "RQ2_qd126_tables/qd126b_fallback_pooled.csv"
NEG = S + "RQ2_qd182_tables/qd182_pooled.csv"
NOIHC = S + "RQ4_tables/rq2_noihc_pooled.csv"
W6P = S + "W6_tables/w6_pooled.csv"
W6C = S + "W6_tables/w6_cells.csv"


def g(comparison, n_t, **extra):
    return {"comparison": comparison, "n_t": str(n_t), "pool_set": "gpl570", **extra}


def cell(cohort, comparison, n_t):
    return {"cohort": cohort, "comparison": comparison, "n_t": str(n_t)}


# mã, đóng góp, loại bằng chứng, câu, {tên: (gói, tệp, khoá dòng, cột, định dạng)}, điều kiện khi viết
CLAIMS = [
    ("CL01", "C3", "confirmatory (H2)",
     "On the three GPL570 cohorts, MVP had a higher AUROC than target-only selection at 5 and 10 samples per class "
     "(inverse-variance pooled difference {a} [95% CI {al}, {ah}] and {b} [{bl}, {bh}]; Holm-adjusted p = {ap} and {bp}), "
     "but not at 20 ({c} [{cl}, {ch}]; p = {cp}).",
     {k + s: (T, POOLED, g("target_only", n), col, f) for k, n in (("a", 5), ("b", 10), ("c", 20))
      for s, col, f in (("", "delta_ivw", ".4f"), ("l", "ci95_ivw_low", ".4f"), ("h", "ci95_ivw_high", ".4f"), ("p", "p_holm", ".3f"))},
     "Nêu kèm CL02; bản gộp IVW bị GSE30219 chi phối."),
    ("CL02", "C3", "descriptive",
     "Heterogeneity was high at 5 and 10 samples per class (I² = {i5} and {i10}), and GSE30219 carried {w5} and {w10} of the "
     "inverse-variance weight; the equal-weight pooled differences were {e5} and {e10}.",
     {"i5": (T, POOLED, g("target_only", 5), "i2", ".2f"), "i10": (T, POOLED, g("target_only", 10), "i2", ".2f"),
      "w5": (T, POOLED, g("target_only", 5), "w_gse30219", ".2f"), "w10": (T, POOLED, g("target_only", 10), "w_gse30219", ".2f"),
      "e5": (T, POOLED, g("target_only", 5), "delta_eq", ".4f"), "e10": (T, POOLED, g("target_only", 10), "delta_eq", ".4f")},
     "Bảng từng cohort đứng trước câu này."),
    ("CL03", "C3", "prespecified sensitivity (W6, rule R1)",
     "With 20 splits, the equal-weight pooled gain over target-only at 5 samples per class was {a} [{al}, {ah}].",
     {"a": (W, W6P, {"pool": "gpl570", "comparison": "C1", "n_t": "5"}, "delta_eq", ".4f"),
      "al": (W, W6P, {"pool": "gpl570", "comparison": "C1", "n_t": "5"}, "ci95_eq_low", ".4f"),
      "ah": (W, W6P, {"pool": "gpl570", "comparison": "C1", "n_t": "5"}, "ci95_eq_high", ".4f")},
     "Khoảng tin cậy bootstrap theo lần chia; các tập kiểm tra trùng khoảng một phần ba bệnh nhân."),
    ("CL04", "C3", "confirmatory (H2c)",
     "On GPL570, MVP was non-inferior to select-on-source and to pooled selection at a margin of 0.01; the pooled differences "
     "at 5, 10 and 20 samples per class were {s5}, {s10}, {s20} and {p5}, {p10}, {p20}.",
     {k + str(n): (T, POOLED, g(c, n), "delta_ivw", ".4f") for k, c in (("s", "select_on_source"), ("p", "pooled")) for n in (5, 10, 20)},
     "Viết 'matched', không viết 'outperformed'. Luôn đi cùng CL05."),
    ("CL05", "C3", "prespecified sensitivity (W6, rule R2: not robust)",
     "On GSE42127 (GPL6884), MVP was lower than select-on-source by {s5} and {s10} and lower than pooled selection by {p5} and "
     "{p10} at 5 and 10 samples per class (20 splits; Holm-adjusted p = {ps5}, {ps10}, {pp5}, {pp10}).",
     {**{k + str(n): (W, W6C, cell("gse42127", c, n), "mean_delta", "abs.3f") for k, c in (("s", "C2"), ("p", "C3")) for n in (5, 10)},
      **{"p" + k + str(n): (W, W6C, cell("gse42127", c, n), "p_holm", ".3f") for k, c in (("s", "C2"), ("p", "C3")) for n in (5, 10)}},
     "Kết luận H2c chỉ bền trên GPL570. Một cohort ở nền tảng khác, không suy rộng cho mọi nền tảng."),
    ("CL06", "C3", "reported only (H2b)",
     "At matched panel size, MVP differed from the immunohistochemistry panels by {a} (IHC-2) and {b} (IHC-4) at 5 samples per "
     "class, with one-sided 95% lower bounds of {al} and {bl} (margin 0.02).",
     {"a": (T, H2B, g("ihc_2", 5), "delta_ivw", ".4f"), "al": (T, H2B, g("ihc_2", 5), "lower_ivw", ".4f"),
      "b": (T, H2B, g("ihc_4", 5), "delta_ivw", ".4f"), "bl": (T, H2B, g("ihc_4", 5), "lower_ivw", ".4f")},
     "Không hiệu chỉnh đa kiểm định; không dùng để kết luận."),
    ("CL07", "C3", "descriptive",
     "Pooled differences to ptLasso were {a} [{al}, {ah}], {b} [{bl}, {bh}] and {c} [{cl}, {ch}] at 5, 10 and 20 samples per class; "
     "to Trans-GLM they were {d} [{dl}, {dh}], {e} [{el}, {eh}] and {f} [{fl}, {fh}].",
     {k + s: (T, POOLED, g(m, n), col, ".4f")
      for k, m, n in (("a", "ptlasso", 5), ("b", "ptlasso", 10), ("c", "ptlasso", 20),
                      ("d", "transglm", 5), ("e", "transglm", 10), ("f", "transglm", 20))
      for s, col in (("", "delta_ivw"), ("l", "ci95_ivw_low"), ("h", "ci95_ivw_high"))},
     "Nói rõ hai phương pháp bị rút về đúng k gen theo quy tắc của bài, không theo thiết kế gốc."),
    ("CL08", "C4", "confirmatory (H4a, threshold rule)",
     "MVP panels were more stable than target-only panels: the pooled difference in the Nogueira index was {a}, {b} and {c} at 5, 10 "
     "and 20 samples per class.",
     {k: (T, H4A, g("mvp_vs_target_only", n), "delta_ivw", ".3f") for k, n in (("a", 5), ("b", 10), ("c", 20))},
     "Bắt buộc đi cùng CL09."),
    ("CL09", "C4", "descriptive",
     "MVP panels were less stable than pooled panels, by {a}, {b} and {c} on the same index.",
     {k: (T, H4A, g("mvp_vs_pooled", n), "delta_ivw", "abs.3f") for k, n in (("a", 5), ("b", 10), ("c", 20))},
     "Select-on-source có chỉ số 1 theo cấu tạo; nói rõ khi nhắc."),
    ("CL10", "C4", "reported only (H4b)",
     "With permuted source labels, MVP fell below target-only by {a}, {b} and {c} AUROC at 5, 10 and 20 samples per class.",
     {k: (T, H4B, {"n_t": str(n), "pool_set": "gpl570"}, "delta_ivw", "abs.3f") for k, n in (("a", 5), ("b", 10), ("c", 20))},
     "Cấu hình chính không có cơ chế tự bảo vệ."),
    ("CL11", "C4", "descriptive",
     "The gain over target-only came from the weights ({p5} [{pl}, {ph}] at 5 samples per class) rather than from the source gene "
     "space ({s5} [{sl}, {sh}]).",
     {"p5": (T, DEC, g("decomp_pi", 5), "delta_ivw", ".4f"), "pl": (T, DEC, g("decomp_pi", 5), "ci95_ivw_low", ".4f"),
      "ph": (T, DEC, g("decomp_pi", 5), "ci95_ivw_high", ".4f"), "s5": (T, DEC, g("decomp_space", 5), "delta_ivw", ".4f"),
      "sl": (T, DEC, g("decomp_space", 5), "ci95_ivw_low", ".4f"), "sh": (T, DEC, g("decomp_space", 5), "ci95_ivw_high", ".4f")},
     "Phân rã dùng khoá seed riêng nên tổng khác CL01 ở chữ số thứ tư; ghi chú dưới bảng."),
    ("CL12", "C4", "descriptive",
     "With permuted source labels, select-on-source and pooled selection fell below target-only by {s5} and {p5} at 5 samples per class; "
     "the variant that allows γ = 0 fell by {m5} (one-sided 95% lower bound {ml5}) and by {m10} at 10 ({ml10}).",
     {"s5": (T, NEG, g("sos_shuffled_vs_target_only", 5), "delta_ivw", "abs.3f"),
      "p5": (T, NEG, g("pooled_shuffled_vs_target_only", 5), "delta_ivw", "abs.3f"),
      "m5": (T, FALL, g("m5_cv_shuffled_vs_target_only", 5), "delta_ivw", "abs.3f"),
      "ml5": (T, FALL, g("m5_cv_shuffled_vs_target_only", 5), "lower_ivw", ".4f"),
      "m10": (T, FALL, g("m5_cv_shuffled_vs_target_only", 10), "delta_ivw", "abs.3f"),
      "ml10": (T, FALL, g("m5_cv_shuffled_vs_target_only", 10), "lower_ivw", ".4f")},
     "Đây là biến thể ablation, không phải cấu hình chính. Ở 5 mẫu mỗi lớp nó chưa về được target-only."),
    ("CL13", "C4", "descriptive",
     "MVP shared on average {a}, {b} and {c} of its panel with select-on-source at 5 samples per class on GSE10245, GSE30219 and GSE37745.",
     {k: (T, OVL, {"cohort": c, "n_t": "5", "other": "select_on_source"}, "mean", ".2f")
      for k, c in (("a", "gse10245"), ("b", "gse30219"), ("c", "gse37745"))},
     "Trùng một phần. Không rút phát biểu tổ hợp với CL12: quy tắc tổ hợp được viết sau khi có số liệu."),
    ("CL14", "C4", "descriptive",
     "Removing the four immunohistochemistry genes from source and target changed the AUROC of MVP by {a}, {b} and {c} at 5, 10 and 20 "
     "samples per class.",
     {k: (T, NOIHC, g("noihc_mvp", n), "delta_ivw", ".4f") for k, n in (("a", 5), ("b", 10), ("c", 20))},
     "Không viết 'no effect'; viết mức thay đổi và khoảng tin cậy."),
]

FORBIDDEN = [
    ("MVP outperforms naive transfer; the stability weights improve accuracy (không kèm so sánh)", "CL04, CL05"),
    ("MVP is more stable than naive transfer; MVP yields more reproducible panels (không kèm đối chứng)", "CL09"),
    ("MVP transfers safely; MVP adapts to source quality", "CL10, CL12"),
    ("The results hold for other platforms or diseases", "CL05; một bài toán, một cohort GPL6884"),
    ("The selected γ is optimal; oracle properties; guaranteed advantage", "Không có mệnh đề nào chứng minh"),
    ("pre-registered, registered", "Dùng 'prespecified hypotheses' hoặc 'an analysis plan fixed and versioned before the results were seen'"),
    ("No difference (khi p không đạt)", "Chỉ viết 'non-inferior' hoặc 'practically equivalent' khi quy tắc tương ứng đạt"),
]


def fmt(value, spec):
    x = float(value)
    if spec.startswith("abs"):
        x, spec = abs(x), spec[3:]
    return format(x, spec).replace("-", "−")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", default=DEFAULT_ZIPS)
    zips = ap.parse_args().zips
    zf = {p: open_package(p, zips)[0] for p in (T, W)}
    cache, numbers, body = {}, [], []
    for cid, contribution, kind, text, spec, condition in CLAIMS:
        values, files = {}, []
        for name, (pkg, member, key, col, f) in spec.items():
            data = cache.setdefault((pkg, member), None) or rows(zf[pkg], member)
            cache[(pkg, member)] = data
            hits = [r for r in data if all(r[c] == v for c, v in key.items())]
            if "k" in data[0] and "k" not in key and len(hits) > 1:
                hits = [r for r in hits if r["k"] in ("avg", "mean", "all", "2,3,5", "2 3 5")]
            if len(hits) != 1:
                raise SystemExit(f"{cid}.{name}: {len(hits)} dòng khớp {key} trong {member}")
            values[name] = fmt(hits[0][col], f)
            if member not in files:
                files.append(member)
            numbers.append({"claim": cid, "slot": name, "printed": values[name], "raw": hits[0][col], "package": f"{pkg}_results.zip",
                            "file": member, "row": "; ".join(f"{c}={v}" for c, v in key.items()), "column": col})
        src = ", ".join(f"`{m.removeprefix(S)}`" for m in files)
        body += [f"### {cid} · {contribution} · {kind}", "", text.format(**values), "", f"- Nguồn: {src}", f"- Điều kiện: {condition}", ""]
    head = ["# 03 · Claims", "",
            "Tệp này do `scripts/make_claims.py` sinh; sửa câu trong script, không sửa ở đây. Mỗi số có một dòng trong "
            "`claims_numbers.csv` (giá trị gốc, gói, tệp, dòng, cột).", "",
            "- Chênh lệch là AUROC(MVP) − AUROC(đối chứng), trung bình theo k ∈ {2, 3, 5}, trừ khi câu nói khác.",
            "- \"Pooled difference\" là bản gộp nghịch đảo phương sai trên ba cohort GPL570; ở 20 mẫu mỗi lớp chỉ còn GSE30219 và GSE37745.",
            "- Câu trong abstract, Results, Discussion và Conclusions phải ứng với một mã CL. Câu không có mã thì không viết.",
            f"- Bảng nguồn: `{T}_results.zip`; riêng W6: `{W}_results.zip`.", "", "## Câu được viết", ""]
    tail = ["## Câu không được viết", ""] + [f"- {a}. Lý do: {b}." for a, b in FORBIDDEN] + [
        "", "## Còn mở", "", "- O63: vì sao MVP thấp hơn chuyển giao đơn giản trên GSE42127. Phân tích mô tả ở tuần 4, chỉ từ tệp đã khoá "
        "(phân bố γ, độ trùng panel). Chưa có câu nào được viết trước khi có phân tích này.", ""]
    (WORK / "03_claims.md").write_text("\n".join(head + body + tail), encoding="utf-8", newline="\n")
    with open(WORK / "claims_numbers.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(numbers[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(numbers)
    print(f"{len(CLAIMS)} câu, {len(numbers)} số")


if __name__ == "__main__":
    main()
