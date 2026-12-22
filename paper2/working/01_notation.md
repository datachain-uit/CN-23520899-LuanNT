# 01 · Ký hiệu và thuật ngữ

Dùng thống nhất trong toàn bài, hình, bảng và tệp bổ sung. Đổi một dòng ở đây thì rà lại cả bài.

## Ký hiệu

| Ký hiệu | Nghĩa trong bài (tiếng Anh) | Ghi chú |
|---|---|---|
| (X_S, y_S) | source data: TCGA, 1,016 samples | RNA-seq, log2(TPM + 1) |
| L_T = (X_T, y_T) | labelled target training set of one run | 2·n_T mẫu khi n_T là số |
| n_T | labelled target samples **per class** | 5, 10, 20, 40 hoặc "pool"; luôn viết "per class" |
| Pool_T, Te_T | target training pool; held-out target test set | Te_T cố định trong mỗi lần chia |
| y ∈ {0, 1} | 0 = LUAD, 1 = LUSC | |
| G, d = \|G\| | gene space shared by source and target | 16,479 (GPL570); 17,235 (GPL6884) |
| P | 5,000 genes of largest variance on the source | không dùng nhãn |
| P_T | 5,000 genes of largest variance on L_T | target-only |
| k, K | panel size; budgets {2, 3, 4, 5, 10} | trung bình chính theo {2, 3, 5} |
| S_k | selected panel, exactly k original genes | |
| π_j | selection frequency of gene j on the source | 100 tập con, mỗi tập nửa số mẫu mỗi lớp |
| ε = 0.05 | offset in the weights | |
| γ ∈ Γ = {0.5, 1, 2} | exponent: reliance on the source | biến thể có thêm 0 |
| w_j = (π_j + ε)^(−γ) | penalty weight | |
| C | inverse regularisation strength of L1 logistic regression | |
| δ = 0.01 | log-loss margin in the choice of γ | không dùng δ cho chênh lệch AUROC |
| Δ | paired difference in AUROC, MVP minus comparator | |
| Δ_space, Δ_π | parts of the gain due to the gene space and to the weights | |
| Φ, Δ_Φ | Nogueira stability index and its difference | d = \|G\| |
| Δ_s, Δ̄ | difference for split s; mean over 20 splits | chỉ ở W6 |

## Thuật ngữ

| Khái niệm | Viết trong bài | Không viết |
|---|---|---|
| Phương pháp đề xuất | MVP (tên trong mã và khoá luận); tên đầy đủ chưa chốt | hai tên cho một phương pháp |
| Chọn gen chỉ trên đích | target-only | baseline (đứng một mình) |
| Panel cố định từ nguồn | select-on-source | source-only |
| Chọn trên dữ liệu ghép | pooled selection | joint, merged |
| Hai chiến lược trên | simple transfer strategies | naive (trong văn bản chính) |
| Bản gộp | inverse-variance (fixed-effect) pooling; equal-weight pooling | meta-analysis |
| Giả thuyết chốt trước | prespecified hypotheses | pre-registered, registered |
| Nhãn nguồn hoán vị | permuted source labels | shuffled, noisy |
| Nền tảng thứ hai | second platform (GPL6884) | external validation |
| Mệnh đề M1–M6 | Proposition 1–6 | theorem |

"Pool" (mức n_T), "pooled selection" (chiến lược) và "pooled difference" (bản gộp cohort) là ba nghĩa khác nhau. Trong bài: "full pool", "pooled selection", "combined difference". Các câu ở `03_claims.md` đổi theo quy ước này khi đưa vào Results.

## Mệnh đề

| Bài 2 | Khoá luận | Nội dung |
|---|---|---|
| Proposition 1 | Mệnh đề 4.1 | đổi thang cột tương đương phạt có trọng số |
| Proposition 2 | Mệnh đề 4.2 | tính lồng nhau khi γ = 0 |
| Proposition 3 | Mệnh đề 4.3 | gen vào đường hệ số đầu tiên |
| Proposition 4 | Mệnh đề 4.4 | đúng k gen |
| Proposition 5 | Mệnh đề 4.5 | không phụ thuộc tập kiểm tra |
| Proposition 6 | Mệnh đề 4.6 | chi phí |
