# Thiết kế: Chức năng 4 — từ tệp CEL đến dự đoán (QĐ344)

Ngày 10/12/2026. Nhánh `demo-cel` tách từ `75dabf6` (nhánh `demo`). Căn cứ: Review 09/12 (QĐ344–QĐ346, Bảng 3),
tài liệu `Demo Document/Quy_trinh_CEL_RMA_ban_day_du_theo_phan_hoi_chat.pdf` và `RMA_KDE_uoc_luong_alpha_mu_sigma_da_sua_hinh.pdf`.

## 1. Mục đích

Cho người xem (hội đồng, giảng viên) thấy đường đi từ một tệp CEL thô đến P(LUSC) **đúng và nhất quán**: mỗi công đoạn
0–8 của tài liệu quy trình được hiển thị, và vector dựng từ tệp CEL khớp với dữ liệu mà mô hình của khoá đã học.
Độ đúng của tính toán dựa vào thư viện đã kiểm chứng (affy, preprocessCore); đóng góp của chức năng là nối các công
đoạn, trực quan hoá chúng và kiểm tính nhất quán bằng số.

## 2. Mục tiêu, không làm, phản mục tiêu

Mục tiêu
- Trang "4. Từ tệp CEL đến dự đoán" hiển thị đủ công đoạn 0–8 cho một bệnh nhân.
- Hai nguồn: (C) kết quả tính sẵn cho 57 bệnh nhân Te_T của khoá demo, không cần R; (A) tải tệp CEL lên và chạy
  trực tiếp khi máy có `Rscript` và tập tham chiếu.
- Khung kiểm nhất quán: (f), (g), (h) của Review 09/12, Bảng 3, cho bệnh nhân đang xem và tổng của 57 bệnh nhân.

Không làm
- Không tự cài RMA (công đoạn 1–5) bằng Python; RMA đóng băng để sau bảo vệ (QĐ344).
- Không áp cho GSE10245, GSE30219, GSE42127, EGFR; không đánh giá tệp CEL của phòng thí nghiệm khác.
- Không sửa `scripts/`, `survey_v2/`; không đổi kết quả đã khoá.

Phản mục tiêu (chạy được nhưng vẫn là thất bại)
- Xác suất hiện ra mà không có bằng chứng vector cùng thang với series matrix.
- Hình của một công đoạn vẽ từ phép tính khác với phép tính cho ra kết quả cuối (hình "minh hoạ" không phải dữ liệu thật).
- Ngưỡng của (g), (h) đổi sau khi thấy kết quả.
- Lời lẽ trên trang gợi ý công cụ chẩn đoán.

## 3. Ràng buộc

- Cổng 18:00 ngày 12/12 (QĐ344); việc bắt buộc của bản thảo làm trước (QĐ346).
- Tính toán nặng và tải dữ liệu chạy trên Kaggle, không trên máy cá nhân.
- Mã mới chỉ ở `app/` (gồm `app/cel/`, cả notebook Kaggle và tài liệu này), `tests/test_app_cel.py`, `requirements-app.txt`, README: đúng danh sách tệp được phép của kiểm (d) trong `tests/test_app_acceptance.py`.
- Commit với tên LuanNT, không có dòng đồng tác giả; push bằng tài khoản lfreedom2750.
- Test và ngưỡng (g), (h) commit trước khi chạy (g), (h).

## 4. Các cách đã cân nhắc

- **A. R tính, Python hiển thị** (chạy trực tiếp tệp tải lên). Đúng QĐ344; cần R trên máy demo; mỗi tệp vài phút.
- **B. Tự cài công đoạn 1–5 bằng Python (RMA đóng băng).** Kiểm soát mọi phép tính nhưng thêm một tầng kiểm tương
  đương với affy; bản đóng băng lệch thang với series matrix nên (g), (h) khó đạt; trái QĐ344. Loại.
- **C. Tính sẵn trên Kaggle, ứng dụng chỉ đọc.** Không cần R, không chờ; chỉ xem được tệp đã chạy.
- **Đã chọn: A kết hợp C** (sinh viên chọn 10/12). C là nền để trình chiếu; A bật khi có R. Cùng một script R cho cả
  hai, nên hình trong ứng dụng và số của (g), (h) đến từ cùng một lần tính.

## 5. Thiết kế

### 5.1. Dữ liệu và khoá

- Khoá demo: GSE37745, lần chia 0, tập con 0, n_T = 5 (L_T 10 mẫu; Te_T 57 mẫu: 35 LUAD, 22 LUSC), k = 5.
- Tệp RAW: `GSE37745_RAW.tar` từ GEO, tải một lần trên Kaggle, ghi SHA-256 của tệp tar và từng tệp CEL. Kiểm đủ tệp
  CEL cho 196 mẫu của series matrix, gồm 169 mẫu của bài toán. Không đưa tệp CEL vào kho.
- Tập tham chiếu: mọi mảng GSE37745 không thuộc Te_T của khoá (196 − 57 = 139 mảng, gồm 24 mẫu "large" và 3 mẫu bị
  loại QC; chúng chỉ dùng cho RMA, không vào mô hình). Lý do: gần lô gốc 196 mảng nhất nên thang giá trị dễ khớp.
- CDF: gói `hgu133plus2cdf` của Bioconductor. Ghi phiên bản R, affy, preprocessCore, hgu133plus2cdf vào kết quả.

### 5.2. Script R `app/cel/rma_stages.R`

Vào: một tệp CEL mới, danh sách tệp tham chiếu, thư mục ra. Ra: kết quả trung gian của **mảng mới** theo định dạng
ở 5.4. Các bước gọi đúng hàm mà `affy::rma` gọi, theo thứ tự:

| Công đoạn | Hàm | Lưu cho mảng mới |
|---|---|---|
| 0 Đọc CEL | `ReadAffy` | ảnh cường độ thu nhỏ (gộp trung bình về khoảng 291 × 291), histogram log₂ cường độ |
| 1 CDF → PM | `pm(abatch)`, `probeNames` | số ô, số probe PM, số probeset; PM của các probeset cần chi tiết (5.4) |
| 2 Hiệu chỉnh nền | `preprocessCore::rma.background.correct` | μ, σ, α; ba đường KDE (m₀, μ, m_S); histogram PM trước/sau |
| 3 Quantile | `preprocessCore::normalize.quantiles` | histogram của mảng mới trước/sau; phân vị tham chiếu (trung bình theo hạng) |
| 4 log₂ | `log2` | histogram sau log₂ |
| 5 Median polish | `preprocessCore::subColSummarizeMedianpolish` | giá trị 54.675 probeset; probe của các probeset chi tiết trước/sau trừ hiệu ứng probe |

- Ràng buộc đúng: kết quả công đoạn 5 của mảng mới phải bằng cột tương ứng của `exprs(affy::rma(abatch))` chạy trên
  cùng tập mảng (sai khác tuyệt đối lớn nhất ≤ 1e−6). Script dừng với lỗi nếu không khớp.
- μ, σ, α và ba đường KDE: preprocessCore không trả tham số ra R. Script tính lại theo `rma_background4.c` (KDE
  Epanechnikov, bandwidth nrd0, lưới 16.384 điểm như tài liệu KDE), rồi áp công thức kỳ vọng có điều kiện. PM hiệu
  chỉnh tính theo cách này phải khớp đầu ra của `rma.background.correct` (sai khác tương đối lớn nhất ≤ 1e−6); không
  khớp thì trang ghi rõ hình KDE là ước lượng lại và không vẽ μ, σ, α như tham số thật.

### 5.3. Công đoạn 6–8 bằng Python (`app/cel/`)

- 6 Probe → gen: bảng probe đại diện `app/cel/gse37745_probe_map.csv` (probeset, gen) tái dựng bằng
  `collapse_probes` của bản dựng GEO trên series matrix GSE37745 và chú giải GPL570; lưu kèm SHA-256. Kiểm (f) xác
  nhận bảng. Vector mức gen = giá trị probeset đại diện của từng gen trong không gian gen của `load_context`.
- 7–8: thay hàng của bệnh nhân trong `ctx.Xt` bằng vector mới rồi gọi `core.rerun_key` (tức `run_arms`). Theo M5 (Mệnh
  đề 4.5), panel, γ và mô hình chỉ phụ thuộc L_T, nên chỉ điểm của hàng bị thay đổi.
- Tệp tải lên (A): vector được đặt vào hàng của một bệnh nhân Te_T cố định (bệnh nhân đầu tiên theo thứ tự trong
  `fewshot_splits.csv`), chỉ đọc điểm của hàng đó; AUROC của lần chạy này không hiển thị. Test kiểm điểm của 56 bệnh
  nhân còn lại, panel và γ trùng bản chạy gốc.

### 5.4. Gói kết quả tính sẵn (C)

- Notebook Kaggle `app/cel/kaggle_cel_pipeline.ipynb`: tải RAW, ghi SHA-256, chạy (f), rồi chạy
  `rma_stages.R` cho từng bệnh nhân Te_T với tập tham chiếu (57 lần RMA trên 140 mảng), rồi (g), (h).
- Định dạng mỗi bệnh nhân: `<sample_id>/stages.json` (tham số, số đếm, phiên bản gói, SHA-256 của tệp CEL) và
  `<sample_id>/arrays.npz` (ảnh thu nhỏ, histogram từng công đoạn, đường KDE, phân vị tham chiếu, giá trị probeset,
  probe của các probeset chi tiết). Probeset chi tiết: mọi probeset của các gen trong panel MVP và target-only ở mọi
  k ∈ {2, 3, 4, 5, 10} của khoá demo.
- Thêm `checks.csv` (một dòng mỗi bệnh nhân: r Pearson trên mọi gen, trung vị và max |Δ| trên gen của hai panel, p
  của hai nhánh từ đường CEL và bản khoá, |Δp|, nhãn ở 0,5) và `summary.json` (đạt/không đạt (f), (g), (h); AUROC hai
  nhánh trên Te_T từ đường CEL và bản khoá).
- Đóng gói `cel_gse37745_split0_subset0_nt5.zip` (ước khoảng 30–60 MB), đường dẫn đặt bằng biến `KLTN_CEL_RESULTS`.

### 5.5. Trang "4. Từ tệp CEL đến dự đoán"

```
[Nguồn: ◉ Bệnh nhân Te_T (tính sẵn)  ○ Tải tệp CEL (cần R)]   [GSM… ▾]
① Cường độ thô     ảnh nhiệt + histogram
② CDF → PM         số ô / probe PM / probeset; PM của một probeset gen trong panel
③ Hiệu chỉnh nền   3 đường KDE (m₀, μ, m_S → α); histogram PM trước/sau; μ, σ, α
④ Quantile + log₂  phân phối mảng mới so với phân vị tham chiếu, trước/sau
⑤ Median polish    probe của một probeset → một giá trị (trước/sau trừ hiệu ứng probe)
⑥ Probe → gen      giá trị các gen của hai panel
⑦–⑧ Dự đoán        z theo L_T, P(LUSC) MVP và target-only
┌ Kiểm nhất quán ───────────────────────────────────────────┐
│ bệnh nhân này: r, |Δ| gen panel, p CEL vs p khoá, cùng nhãn   │
│ 57 bệnh nhân: (f) (g) (h) đạt/không; AUROC CEL vs khoá        │
└──────────────────────────────────────────────────────────┘
```

- Khoá của trang cố định là khoá demo; thanh bên của trang 1–3 không đổi.
- Ô tải tệp chỉ hiện khi tìm thấy `Rscript` và thư mục tham chiếu (`KLTN_CEL_REF`); nếu không, ghi lý do.
- Tệp tải lên: kiểm đầu tệp là CEL của HG-U133 Plus 2.0; không có khung kiểm nhất quán (không có giá trị gốc để so),
  thay bằng câu ghi rõ điều đó.
- Câu cảnh báo trên trang: chỉ GPL570 và GSE37745; tập tham chiếu là bệnh nhân của chính cohort; chưa đánh giá tệp CEL
  của phòng thí nghiệm khác; xác suất là đầu ra của mô hình, chưa hiệu chuẩn; không phải công cụ chẩn đoán.

### 5.6. Kiểm chấp nhận (Review 09/12, Bảng 3)

| Kiểm | Ngưỡng |
|---|---|
| (f) bảng probe áp lên series matrix so với tệp biểu hiện của bản dựng, mọi mẫu của bài toán, mọi gen | max |Δ| ≤ 1e−6 |
| (g) vector gen từ CEL so với giá trị huấn luyện, mỗi bệnh nhân Te_T | r Pearson ≥ 0,98 với mọi bệnh nhân; báo trung vị và max |Δ| trên gen hai panel |
| (h) xác suất hai nhánh từ đường CEL so với bản khoá | |Δp| ≤ 0,05 và cùng nhãn ở 0,5 với mọi bệnh nhân; AUROC lệch ≤ 0,01; panel và γ trùng |

`tests/test_app_cel.py` ghi các ngưỡng này thành hằng số và được commit trước khi notebook chạy (g), (h). Test chạy
được bằng một lệnh trên gói kết quả; phần cần R tự bỏ qua khi không có R.

### 5.7. Cổng 18:00 ngày 12/12

- Đạt cả ba và test chạy một lệnh: gộp `demo-cel` vào `demo`; Mục 5.8 thêm một đoạn và bảng nhỏ (f)–(h); Phụ lục D
  thêm cách cài R, lệnh chạy, ba dòng kiểm; trích Irizarry 2003 và Gautier 2004 (QĐ345 c).
- Không đạt hoặc chưa xong: ở lại `demo-cel`, không vào `kltn-final`; Mục 7.2 thêm một câu, không số liệu.
- Dừng sớm: nếu tối 11/12 (g) chưa đạt, dừng tích hợp và báo trong email 12/12.

### 5.8. Khác với giả định của Review 09/12 (báo trong email 12/12)

- Te_T của khoá demo có 57 bệnh nhân, không phải 35–40; tập tham chiếu 139 mảng, không phải khoảng 130. Thời gian
  tính trên Kaggle ước 1–2 giờ, đo lại khi chạy.
- Bài toán có 169 mẫu sau QC (series matrix 196 mảng; 172 LUAD/LUSC trước QC). Kiểm (f) so trên 169 mẫu của tệp
  biểu hiện của bản dựng; kiểm đủ tệp CEL tính trên cả 196 mảng.
- Tập tham chiếu gồm cả mẫu "large" và mẫu bị loại QC (quyết định của sinh viên ngày 10/12, mục 5.1).

## 6. Để người cài đặt quyết định

- Cách gộp ảnh thu nhỏ, số bin của histogram, bảng màu; thư viện vẽ (matplotlib như trang 1–3).
- Cấu trúc hàm trong `app/cel/`; cách gọi `Rscript` (subprocess, thư mục tạm).
- Probeset nào hiển thị mặc định ở ② và ⑤ (đề xuất: probeset đại diện của gen hạng 1 trong panel MVP).
- Cách cài R trên Kaggle (kernel R hoặc `apt`/`BiocManager` trong kernel Python), miễn ghi phiên bản gói.
