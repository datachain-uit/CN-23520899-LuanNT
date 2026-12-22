# 04 · Dàn ý, hình, bảng

## Tên bài đề xuất

1. *Source-guided penalty weights for few-shot gene panel selection under a fixed budget: a prespecified evaluation across four cohorts and two platforms*
2. *Transferring gene selection frequencies from RNA-seq to small microarray cohorts for exact-size panels: a method and a prespecified evaluation*
3. *When does a large source cohort help select a small gene panel? A prespecified evaluation of source-guided selection in lung cancer histology*

Tên 1 nêu cả phương pháp và thiết kế. Tên 2 nêu rõ thứ được chuyển giao. Tên 3 đặt câu hỏi của trục 2 lên trước, hợp nhất với các kết quả ngang và âm. Cả ba không hứa ưu thế.

## Mục con

**Background**
1. Vì sao cần panel nhỏ khi cohort hoặc nền tảng mới chỉ có vài mẫu gán nhãn mỗi lớp
2. Các cách dùng thông tin ngoài trong mô hình thưa; Bảng 1
3. Khoảng trống: đúng k gen, đích ít mẫu, nguồn khác nền tảng
4. Câu hỏi và đóng góp C1–C4

**Methods**
1. Study design and aim
2. Cohorts and quality control (Bảng 2)
3. Gene mapping and shared gene space
4. Few-shot design
5. Problem setting
6. Source-guided penalty weights (Hình 1, Hình 2)
7. Selecting exactly k genes; Algorithm 1
8. Choice of γ
9. Properties and cost (Proposition 1–6; chứng minh ở Additional file 1)
10. Comparators
11. Classifier and metrics
12. Hypotheses and decision rules (Bảng 3)
13. Statistical analysis
14. Sensitivity and mechanism analyses
15. Blinding, checks and software; câu khai báo dùng LLM

**Results**
1. Results by cohort (Bảng 4, Hình 3)
2. Against target-only selection: CL01, CL02
3. Against simple transfer and knowledge panels: CL04, CL06 (Hình 4)
4. Sensitivity to the splits and the second platform: CL03, CL05 (Hình 5)
5. Panel stability: CL08, CL09 (Hình 6a)
6. Where the gain comes from: CL11, CL13, CL14
7. Permuted source labels: CL10, CL12 (Hình 6b)
8. Descriptive comparison with ptLasso and Trans-GLM: CL07

**Discussion**
1. Nguồn giúp gì: danh tính gen và nhãn nguồn
2. Khi nào chuyển giao đơn giản là đủ (Bảng 5)
3. Nền tảng thứ hai (O63)
4. Nguồn không có thông tin
5. Giới hạn: ba cohort gộp, gần mức trần, một cohort GPL6884, 20 lần chạy không độc lập, dữ liệu hồi cứu

**Conclusions · List of abbreviations · Declarations** (bảy tiêu đề bắt buộc, xem `05_format_bmc.md`)

## Hình (vẽ mới)

| Hình | Nội dung | Tệp nguồn | Rộng |
|---|---|---|---|
| 1 | Hai pha của MVP | không có số liệu | 170 mm |
| 2 | w_j theo π_j | công thức | 85 mm |
| 3 | Δ so với target-only theo cohort và n_T | `RQ2_tables/rq2_cells.csv` | 170 mm |
| 4 | Δ gộp so với từng nhánh, có biên | `RQ2_tables/rq2_pooled.csv`, `rq2_h2b.csv` | 170 mm |
| 5 | Δ_s của 20 lần chia, GSE42127 cạnh GPL570 | `W6_tables/w6_split_values.csv`, `w6_cells.csv` | 170 mm |
| 6 | (a) Δ_Φ; (b) Δ với nhãn nguồn hoán vị | `RQ4_tables/rq4_h4a_pooled.csv`, `rq4_h4b_pooled.csv`, `RQ2_qd182_tables/qd182_pooled.csv` | 170 mm |

## Bảng

| Bảng | Nội dung | Tệp nguồn |
|---|---|---|
| 1 | So sánh cơ chế các phương pháp liên quan | tài liệu gốc |
| 2 | Cohort sau kiểm soát chất lượng | thẻ dữ liệu của từng cohort |
| 3 | Giả thuyết, so sánh, biên, loại | kế hoạch thực nghiệm v2.8 |
| 4 | AUROC của MVP và target-only theo cohort | `RQ2_tables/rq2_cells.csv` |
| 5 | Chọn chiến lược theo nền tảng, n_T, ưu tiên | suy từ CL01–CL12 |

## Tệp bổ sung

| Tệp | Nội dung | Định dạng |
|---|---|---|
| Additional file 1 | Chứng minh Proposition 1–6, chi tiết cài đặt | .pdf |
| Additional file 2 | Bảng từng ô (cohort, n_T, k, nhánh), chỉ số phụ, phân bố γ, độ trùng panel | .xlsx |
| Additional file 3 | Kế hoạch thực nghiệm, quy tắc đọc, các cổng kiểm và thời điểm mở kết quả | .pdf |
