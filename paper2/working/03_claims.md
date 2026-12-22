# 03 · Claims

Tệp này do `scripts/make_claims.py` sinh; sửa câu trong script, không sửa ở đây. Mỗi số có một dòng trong `claims_numbers.csv` (giá trị gốc, gói, tệp, dòng, cột).

- Chênh lệch là AUROC(MVP) − AUROC(đối chứng), trung bình theo k ∈ {2, 3, 5}, trừ khi câu nói khác.
- "Pooled difference" là bản gộp nghịch đảo phương sai trên ba cohort GPL570; ở 20 mẫu mỗi lớp chỉ còn GSE30219 và GSE37745.
- Câu trong abstract, Results, Discussion và Conclusions phải ứng với một mã CL. Câu không có mã thì không viết.
- Bảng nguồn: `rq2_rq4_all_43b36e9_results.zip`; riêng W6: `w6_tables_089965f_results.zip`.

## Câu được viết

### CL01 · C3 · confirmatory (H2)

On the three GPL570 cohorts, MVP had a higher AUROC than target-only selection at 5 and 10 samples per class (inverse-variance pooled difference 0.0093 [95% CI 0.0019, 0.0166] and 0.0072 [0.0004, 0.0140]; Holm-adjusted p = 0.020 and 0.038), but not at 20 (0.0059 [−0.0019, 0.0136]; p = 0.069).

- Nguồn: `RQ2_tables/rq2_pooled.csv`
- Điều kiện: Nêu kèm CL02; bản gộp IVW bị GSE30219 chi phối.

### CL02 · C3 · descriptive

Heterogeneity was high at 5 and 10 samples per class (I² = 0.82 and 0.68), and GSE30219 carried 0.86 and 0.77 of the inverse-variance weight; the equal-weight pooled differences were 0.0343 and 0.0217.

- Nguồn: `RQ2_tables/rq2_pooled.csv`
- Điều kiện: Bảng từng cohort đứng trước câu này.

### CL03 · C3 · prespecified sensitivity (W6, rule R1)

With 20 splits, the equal-weight pooled gain over target-only at 5 samples per class was 0.0373 [0.0299, 0.0461].

- Nguồn: `W6_tables/w6_pooled.csv`
- Điều kiện: Khoảng tin cậy bootstrap theo lần chia; các tập kiểm tra trùng khoảng một phần ba bệnh nhân.

### CL04 · C3 · confirmatory (H2c)

On GPL570, MVP was non-inferior to select-on-source and to pooled selection at a margin of 0.01; the pooled differences at 5, 10 and 20 samples per class were 0.0001, 0.0001, −0.0002 and 0.0002, 0.0007, 0.0003.

- Nguồn: `RQ2_tables/rq2_pooled.csv`
- Điều kiện: Viết 'matched', không viết 'outperformed'. Luôn đi cùng CL05.

### CL05 · C3 · prespecified sensitivity (W6, rule R2: not robust)

On GSE42127 (GPL6884), MVP was lower than select-on-source by 0.018 and 0.011 and lower than pooled selection by 0.018 and 0.010 at 5 and 10 samples per class (20 splits; Holm-adjusted p = 0.019, 0.021, 0.015, 0.012).

- Nguồn: `W6_tables/w6_cells.csv`
- Điều kiện: Kết luận H2c chỉ bền trên GPL570. Một cohort ở nền tảng khác, không suy rộng cho mọi nền tảng.

### CL06 · C3 · reported only (H2b)

At matched panel size, MVP differed from the immunohistochemistry panels by −0.0021 (IHC-2) and −0.0038 (IHC-4) at 5 samples per class, with one-sided 95% lower bounds of −0.0118 and −0.0093 (margin 0.02).

- Nguồn: `RQ2_tables/rq2_h2b.csv`
- Điều kiện: Không hiệu chỉnh đa kiểm định; không dùng để kết luận.

### CL07 · C3 · descriptive

Pooled differences to ptLasso were 0.0065 [−0.0003, 0.0133], 0.0078 [0.0013, 0.0143] and 0.0036 [−0.0015, 0.0086] at 5, 10 and 20 samples per class; to Trans-GLM they were 0.0123 [0.0021, 0.0225], 0.0095 [0.0008, 0.0182] and 0.0055 [−0.0014, 0.0124].

- Nguồn: `RQ2_tables/rq2_pooled.csv`
- Điều kiện: Nói rõ hai phương pháp bị rút về đúng k gen theo quy tắc của bài, không theo thiết kế gốc.

### CL08 · C4 · confirmatory (H4a, threshold rule)

MVP panels were more stable than target-only panels: the pooled difference in the Nogueira index was 0.462, 0.479 and 0.384 at 5, 10 and 20 samples per class.

- Nguồn: `RQ4_tables/rq4_h4a_pooled.csv`
- Điều kiện: Bắt buộc đi cùng CL09.

### CL09 · C4 · descriptive

MVP panels were less stable than pooled panels, by 0.443, 0.342 and 0.289 on the same index.

- Nguồn: `RQ4_tables/rq4_h4a_pooled.csv`
- Điều kiện: Select-on-source có chỉ số 1 theo cấu tạo; nói rõ khi nhắc.

### CL10 · C4 · reported only (H4b)

With permuted source labels, MVP fell below target-only by 0.135, 0.046 and 0.017 AUROC at 5, 10 and 20 samples per class.

- Nguồn: `RQ4_tables/rq4_h4b_pooled.csv`
- Điều kiện: Cấu hình chính không có cơ chế tự bảo vệ.

### CL11 · C4 · descriptive

The gain over target-only came from the weights (0.0101 [0.0026, 0.0176] at 5 samples per class) rather than from the source gene space (−0.0004 [−0.0026, 0.0017]).

- Nguồn: `RQ2_qd97_tables/qd97a_decomposition_pooled.csv`
- Điều kiện: Phân rã dùng khoá seed riêng nên tổng khác CL01 ở chữ số thứ tư; ghi chú dưới bảng.

### CL12 · C4 · descriptive

With permuted source labels, select-on-source and pooled selection fell below target-only by 0.255 and 0.289 at 5 samples per class; the variant that allows γ = 0 fell by 0.024 (one-sided 95% lower bound −0.0368) and by 0.003 at 10 (−0.0064).

- Nguồn: `RQ2_qd182_tables/qd182_pooled.csv`, `RQ2_qd126_tables/qd126b_fallback_pooled.csv`
- Điều kiện: Đây là biến thể ablation, không phải cấu hình chính. Ở 5 mẫu mỗi lớp nó chưa về được target-only.

### CL13 · C4 · descriptive

MVP shared on average 0.49, 0.74 and 0.51 of its panel with select-on-source at 5 samples per class on GSE10245, GSE30219 and GSE37745.

- Nguồn: `RQ2_qd126_tables/qd126a_overlap_summary.csv`
- Điều kiện: Trùng một phần. Không rút phát biểu tổ hợp với CL12: quy tắc tổ hợp được viết sau khi có số liệu.

### CL14 · C4 · descriptive

Removing the four immunohistochemistry genes from source and target changed the AUROC of MVP by 0.0018, 0.0002 and 0.0009 at 5, 10 and 20 samples per class.

- Nguồn: `RQ4_tables/rq2_noihc_pooled.csv`
- Điều kiện: Không viết 'no effect'; viết mức thay đổi và khoảng tin cậy.

## Câu không được viết

- MVP outperforms naive transfer; the stability weights improve accuracy (không kèm so sánh). Lý do: CL04, CL05.
- MVP is more stable than naive transfer; MVP yields more reproducible panels (không kèm đối chứng). Lý do: CL09.
- MVP transfers safely; MVP adapts to source quality. Lý do: CL10, CL12.
- The results hold for other platforms or diseases. Lý do: CL05; một bài toán, một cohort GPL6884.
- The selected γ is optimal; oracle properties; guaranteed advantage. Lý do: Không có mệnh đề nào chứng minh.
- pre-registered, registered. Lý do: Dùng 'prespecified hypotheses' hoặc 'an analysis plan fixed and versioned before the results were seen'.
- No difference (khi p không đạt). Lý do: Chỉ viết 'non-inferior' hoặc 'practically equivalent' khi quy tắc tương ứng đạt.

## Còn mở

- O63: vì sao MVP thấp hơn chuyển giao đơn giản trên GSE42127. Phân tích mô tả ở tuần 4, chỉ từ tệp đã khoá (phân bố γ, độ trùng panel). Chưa có câu nào được viết trước khi có phân tích này.
