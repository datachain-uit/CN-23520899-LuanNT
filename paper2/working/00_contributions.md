# 00 · Hợp đồng đóng góp C1–C4

Tuần 1 (hạn 27/12/2026). Nội dung đối chiếu với đóng góp 5 ở Mục 1.5 của khoá luận. Không tự thêm hoặc xoá một Ci.

Bài có hai trục. Trục 1 là một quy tắc chuyển giao đơn giản, kiểm tra được. Trục 2 là một đánh giá có giả thuyết và quy tắc đọc chốt trước khi xem kết quả. Bài không theo khuôn "phương pháp mới tốt hơn mọi baseline".

## C1 · Phương pháp MVP

- **Phát biểu:** We use the selection frequencies of stability selection on a large source cohort as gene-specific L1 penalty weights on a small target cohort, and return exactly k genes.
- **Gồm:** w_j = (π_j + ε)^(−γ); chọn đúng k gen; chọn γ bằng log-loss ngoài phần, chỉ trong L_T; các tính chất M1–M6.
- **Không nhận là mới:** dạng phạt L1 có trọng số (cùng họ adaptive lasso, prior lasso); phép đổi thang cột; ý tưởng phạt nhẹ biến nguồn đã chọn (ptLasso).
- **Methods:** Problem setting; Source-guided penalty weights; Choice of γ; Properties; Cost.
- **Results:** Where the gain comes from (CL11); γ ablation.
- **Bằng chứng:** khoá luận Chương 4, Phụ lục C; `tests/test_mvp_properties.py`.

## C2 · Thiết kế đánh giá chốt trước

- **Phát biểu:** We evaluate transfer under a plan fixed and versioned before the results were seen, with superiority, non-inferiority and stability criteria, a 20-split sensitivity analysis and a permuted-source-label control.
- **Gồm:** H2, H2b, H2c, H4a, H4b; thứ tự mù; bootstrap hai tầng; Holm; W6 với quy tắc đọc R1, R2.
- **Phải nói rõ:** kế hoạch có quản lý phiên bản, không đăng ký công khai. Cách tính sai số chuẩn của H4a chốt sau kế hoạch nhưng trước khi mở kết quả. Quy tắc tổ hợp của phân tích cơ chế viết sau khi có số liệu, nên không dùng để kết luận.
- **Methods:** Few-shot design; Hypotheses and decision rules; Statistical analysis; Blinding and checks.
- **Results:** Sensitivity to the splits (CL03, CL05).
- **Bằng chứng:** `docs/de-cuong/KBTN-v2.8-2026-12-06.docx`; `config.json` của các gói bảng (giờ mở kết quả); gói W6.

## C3 · Hiệu năng: khi nào nguồn giúp, ngang hoặc hại

- **Phát biểu:** Source guidance improved AUROC over target-only selection at 5 and 10 samples per class, matched two simple transfer strategies on one platform, and fell below them on a second platform.
- **Results:** Per-cohort results; Against target-only (CL01–CL03); Against simple transfer (CL04, CL05); Knowledge panels (CL06); ptLasso and Trans-GLM (CL07).
- **Discussion:** hướng dẫn chọn chiến lược; chuyển giao sang nền tảng khác.
- **Còn thiếu:** phân tích O63 (tuần 4).

## C4 · Độ ổn định và cơ chế

- **Phát biểu:** The panels were more stable than target-only panels but less stable than pooled ones, and the benefit depended on the label information in the source.
- **Results:** Panel stability (CL08, CL09); Permuted source labels (CL10, CL12); Panel overlap (CL13); IHC ablation (CL14).

## Kiểm tính đầy đủ

| | Methods | Results | Cột trong bảng so sánh cơ chế | Ý trong Background | Mệnh đề trong abstract |
|---|---|---|---|---|---|
| C1 | có | CL11, ablation γ | Cách đưa thông tin nguồn; đúng k | có | có |
| C2 | có | CL03, CL05 | Khi nguồn không có ích | có | có |
| C3 | có | CL01–CL07 | Đích ít mẫu; khác nền tảng | có | có |
| C4 | có | CL08–CL14 | Khi nguồn không có ích | có | có |
