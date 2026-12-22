# Bài 2

Hồ sơ viết và script của bài 2. Mã thực nghiệm ngoài thư mục này không đổi so với `kltn-final`.

| Tệp | Nội dung |
|---|---|
| `working/00_contributions.md` | đóng góp C1–C4 |
| `working/01_notation.md` | ký hiệu, thuật ngữ |
| `working/02_baselines.md`, `baseline_sources.csv` | các nhánh so sánh và nguồn kết quả |
| `working/03_claims.md`, `claims_numbers.csv` | câu được viết, câu không được viết, nguồn từng số |
| `working/04_outline.md` | tên bài, dàn ý, hình, bảng |
| `working/05_format_bmc.md` | định dạng của tạp chí |
| `main.tex` | khung bản thảo |
| `sn-jnl.cls`, `sn-vancouver-num.bst` | mẫu LaTeX của Springer Nature, bản 12/2024, giữ nguyên (giấy phép LPPL) |
| `references.bib` | danh mục tham khảo |

Biên dịch: `latexmk -pdf main.tex`.

Sinh lại hai bảng nguồn (đọc các zip kết quả đã khoá, không ghi vào chúng):

    python paper2/scripts/make_baseline_sources.py --zips <thư mục zip>
    python paper2/scripts/make_claims.py --zips <thư mục zip>
