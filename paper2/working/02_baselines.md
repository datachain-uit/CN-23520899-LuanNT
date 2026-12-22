# 02 · Các nhánh so sánh và nguồn kết quả

Bảng đầy đủ ở `baseline_sources.csv` (gói, SHA-256, tệp, commit, ngày chạy, số dòng, n_T, k), sinh bằng `scripts/make_baseline_sources.py`. Script dừng nếu mã băm của gói khác bản đã khoá, nếu một nhánh thiếu cohort, hoặc nếu lần chạy không truy vết được.

**Kết quả kiểm: 20/20 nhánh có kết quả thô trong gói của bài 2, đủ bốn cohort; mọi commit nằm trong lịch sử của `kltn-final`.** Không nhánh nào phải lấy số từ kho khác, và không cần chạy lại.

## Nhánh chính

| Nhánh | Chọn gen trên | Tinh chỉnh trong L_T | Gói | Commit | n_T | Vai trò |
|---|---|---|---|---|---|---|
| MVP | L_T, trọng số từ nguồn | γ | rq2_mvp | 1b7c021 | 5, 10, 20, 40, pool | đề xuất |
| Target-only | L_T | không | rq2_mvp | 1b7c021 | 5, 10, 20, 40, pool | H2, H4a |
| Select-on-source | TCGA | không | rq2_mvp | 1b7c021 | 5, 10, 20 | H2c |
| Pooled | TCGA ghép L_T | không | rq2_mvp | 1b7c021 | 5, 10, 20 | H2c |
| IHC-2, IHC-4 | panel cố định | không | rq2_mvp | 1b7c021 | mọi mức; chỉ k = 2 và k = 4 | H2b |
| ptLasso | TCGA rồi L_T | α | rq2_r_all | 7f097da | 5, 10, 20, 40, pool | mô tả |
| Trans-GLM | TCGA và L_T | cấu hình mặc định của glmtrans | rq2_r_all | 7f097da | 5, 10, 20, 40, pool | mô tả |

Mọi nhánh dùng cùng L_T, Te_T và cùng bộ phân loại L2 trên k gen. Chỉ MVP, ptLasso và Trans-GLM có siêu tham số riêng ở bước chọn gen; phần Methods phải nói điều này.

## Đối chứng và ablation

| Nhánh | Gói | Commit | Dùng cho |
|---|---|---|---|
| Target-only trên không gian gen của nguồn | rq2_mvp | 1b7c021 | phân rã lợi ích (CL11) |
| MVP cho phép γ = 0 | rq2_mvp | 1b7c021 | ablation |
| MVP và biến thể γ = 0, nhãn nguồn hoán vị | rq4_h4b_noihc | d74b8c0 | H4b (CL10), CL12 |
| Select-on-source và pooled, nhãn nguồn hoán vị | qd182_d3_shuffled | c36c8c7 | CL12 |
| MVP và target-only, bỏ bốn gen IHC | rq4_h4b_noihc | d74b8c0 | CL14 |
| MVP, target-only, select-on-source, pooled, 20 lần chia | w6_mvp_20 | 089965f | CL03, CL05 |

Bảng tổng hợp: `rq2_rq4_all_43b36e9` (42/42 tệp trùng bản đã nộp) và `w6_tables_089965f`.

## Không có kết quả, nên không viết vào bài

- **Source-only** (áp thẳng mô hình nguồn): không có trong gói của bài 2. Không đưa vào bài.
- **GSE30219 cộng 39 mẫu basaloid:** gói của bài 2 không có kết quả MVP hay baseline trên bộ này; `w5_bas_vs_sqc_bfe4647` chỉ so tâm lớp. Đoạn "sensitivity analysis" về basaloid ở Mục 4.1 của `docs/paper2/Experimental-setup-draft-2026-11-19.md` phải bỏ khi viết Methods.
- **Prior lasso, Transfer Lasso, Trans-Lasso, PERSIST:** chưa chạy. Chỉ bàn cơ chế trong Background.
