# Thiết kế giao diện demo: ba phong cách A / B / C, mặc định C

Ngày 10/12/2026. Nhánh `demo-cel`. Áp dụng cho cả 4 trang của `app/app.py`.

## 1. Mục đích và người xem

Giao diện hiện tại là Streamlit mặc định: theo chế độ tối của hệ điều hành, font Source Sans, chữ và bảng không phân
cấp, trông "đơn sơ, tối, như AI sinh ra". Người xem là hội đồng bảo vệ (máy chiếu), giảng viên hướng dẫn, sinh viên,
người làm khoa học, và ảnh chụp đưa vào khoá luận. Vì vậy giao diện phải:

- sáng, tương phản đủ trên máy chiếu, chữ tiếng Việt có dấu rõ;
- có dáng một công cụ tin sinh học nghiêm túc (tham khảo cBioPortal, Expression Atlas, GEPIA2: nền trắng, một màu
  thương hiệu, biểu đồ là trung tâm);
- chụp màn hình đưa thẳng vào khoá luận được.

**Không đổi:** mọi con số, phép tính, tên nhánh, lời cảnh báo `core.DISCLAIMER`; `app/core.py` và `app/cel/*` (trừ
màu và font của hình). **Không thêm** phân tích mới.

**Hỏng nếu:** một con số hiển thị khác trước; cảnh báo chẩn đoán bị mờ hoặc mất; app cần mạng để hiện font; kiểm (d)
hoặc các test hiện có không còn đạt.

## 2. Ba phong cách (đã chọn qua mockup ngày 10/12)

| | A · Atlas | B · Journal | C · Lab dashboard (mặc định) |
|---|---|---|---|
| Cảm giác | cổng dữ liệu EMBL-EBI | hình trong bài báo | bảng điều khiển phòng lab |
| Nền trang / thanh bên | trắng / `#f3f7f8` | `#fbfbf8` / `#f5f4ef` | `#f5f6fa` / trắng |
| Màu nhấn giao diện | `#0f7c85` (dải tiêu đề gradient `#0b5e66→#0f7c85`) | `#1d3557` (chữ navy) | `#4338ca` |
| Khối nội dung | viền mảnh xanh xám | không viền, gạch trên 2px, chú thích "Hình n." | thẻ trắng bo 12px, bóng nhẹ |
| Tiêu đề | Be Vietnam Pro 600 | Source Serif 4 600 | Be Vietnam Pro 700 |
| Chuỗi 1 / chuỗi 2 trên biểu đồ | `#00939e` / `#e8590c` | `#2f5c9e` / `#c8553d` | `#4338ca` / `#e8590c` |

Cặp màu chuỗi của mỗi phong cách đã qua `validate_palette.js` của skill dataviz (`--mode light`, nền trắng): đạt dải
sáng, độ bão hoà, tách mù màu (ΔE ≥ 16,8), tách mắt thường (ΔE ≥ 27,6), tương phản ≥ 3:1. Màu "trước/khác" là xám
`#98a2b3`. Chuỗi 1 luôn là MVP (hoặc "sau" ở các hình công đoạn), chuỗi 2 luôn là target-only, ở mọi trang.

## 3. Chuyển phong cách

- Nút icon `:material/palette:` ở góc phải trên vùng nội dung, mở `st.popover` với ba lựa chọn A / B / C có ô màu.
- Lựa chọn lưu ở `st.session_state["giaodien"]` và ghi lên URL `?giaodien=a|b|c`; mở URL có tham số là vào đúng phong
  cách (để chụp ảnh khoá luận). Không có tham số → C.
- Đổi phong cách chỉ đổi CSS và màu/font matplotlib; không chạy lại phép tính (cache giữ nguyên).

## 4. Chữ

- **Be Vietnam Pro** (400, 500, 600, 700) cho chữ và tiêu đề; **JetBrains Mono** (400, 500) cho mã GSM, probeset, tên
  tệp và số kiểm dạng `8.9e-15`; **Source Serif 4** (600) cho tiêu đề của B.
- Be Vietnam Pro không có chữ Hy Lạp: μ σ α γ π Δ lấy từ **Inter** (chỉ tập con Hy Lạp + ký hiệu toán) qua
  `font-family: 'Be Vietnam Pro', 'Inter Greek', sans-serif`.
- **Chạy không cần mạng:** font tự lưu trong `app/ui/fonts/` (tập con Latin + tiếng Việt + Hy Lạp, woff2, cắt bằng
  fontTools), nhúng base64 vào CSS. Kèm `OFL.txt` (cả bốn font là SIL Open Font License).
- Hình matplotlib dùng cùng font (đăng ký TTF qua `font_manager.addfont`), số trong ô số liệu dùng chữ số đều cột.

## 5. Bố cục chung (cả 4 trang, mọi phong cách)

- **Thanh bên:** logo `genetics` + "MVP · RQ2" + một dòng tên đề tài; ô chọn khoá như hiện nay; chọn trang dạng danh
  sách có icon (`bar_chart`, `replay`, `person_search`, `biotech`); dưới cùng ô "Khoá đang xem".
- **Đầu trang:** tiêu đề trang + dòng phụ (cohort, khoá); nút đổi phong cách ở góc phải; hộp cảnh báo `core.DISCLAIMER`
  luôn hiện (màu cảnh báo vàng, icon `info`).
- **Số liệu chính:** `st.metric` giữ nguyên, CSS biến thành ô số (viền, nhãn nhỏ xám, số lớn).
- **Bảng:** `st.dataframe` giữ nguyên; theme sáng của Streamlit cho bảng (xem §7).
- **Huy hiệu trạng thái** (khớp affy::rma, (g) đạt…): luôn icon + chữ, không chỉ màu; xanh `#067647` trên `#ecfdf3`,
  lỗi đỏ `#b42318` trên `#fef3f2`.
- **Trang 4:** thêm thanh quy trình 7 ô có icon (`description` ① CEL, `grid_on` ② CDF, `blur_on` ③ Nền, `equalizer` ④
  Phân vị, `tune` ⑤ Polish, `genetics` ⑥ Gen, `insights` ⑦⑧ Dự đoán). Thanh này đứng yên như hàng tab: bấm một ô thì
  phần dưới chỉ hiện thẻ của công đoạn đó (không cuộn trang); ô đang xem tô đặc; `?buoc=1..7` mở thẳng một bước.
  Thẻ "Kiểm nhất quán" luôn hiện dưới thẻ công đoạn.
- Icon dùng Material Symbols Rounded mà Streamlit đã đóng gói sẵn (không cần mạng): cú pháp `:material/…:` trong chữ
  Streamlit, hoặc `<span class="material-symbols-rounded">` trong HTML tự viết.

## 6. Biểu đồ

- Theo skill dataviz: một trục, đường 2px, điểm ≥ 8px, lưới và trục nhạt, nhãn ghi thẳng trên đường khi ≤ 4 chuỗi,
  tiêu đề hình nói hình vẽ gì, chữ dùng màu chữ (không dùng màu chuỗi).
- Trang 1 (Δ theo n_T, 4 cohort): cohort đang chọn tô màu chuỗi 1, ba cohort còn lại xám, nhãn tên cohort ở cuối
  đường (thay chú giải).
- Trang 4: "trước" xám, "sau" màu chuỗi 1; MVP / target-only theo §2.
- Một hàm `ui.mpl_style(theme)` đặt rcParams (font, màu chữ, lưới, viền) cho mọi hình.

## 7. Kỹ thuật và ràng buộc

- Mã mới nằm trong `app/ui/` (`__init__.py` với `apply(st)`, `theme_switcher(st)`, `mpl_style()`, `badge()`,
  `stepper()`; `themes/{a,b,c}.css`; `fonts/`). Mọi tệp trong `app/*` → kiểm (d) vẫn đạt.
- CSS chèn bằng `st.html("<style>…</style>")` mỗi lần chạy; bám vào `data-testid` của Streamlit 1.68 (đã khoá
  `streamlit==1.68.0` trong `requirements-app.txt`).
- Nền sáng bắt buộc (bảng `st.dataframe` vẽ bằng canvas theo theme của Streamlit, CSS không đổi được): README chạy app
  bằng `--theme.base light`; ngoài ra `app/run_demo.ps1` gói sẵn lệnh. Nếu ai chạy không có cờ, CSS vẫn cho nền sáng,
  chỉ bảng có thể tối.
- Test hiện có dựa vào `st.warning` (cảnh báo), `st.metric`, `st.markdown`/`st.subheader` chứa ①–⑦ và "Kiểm nhất
  quán": giữ nguyên các phần tử gốc này, chỉ thêm HTML trang trí xung quanh.

## 8. Kiểm khi làm xong

- Toàn bộ `tests/test_app_*.py` đạt như trước (34 đạt, 4 bỏ qua) cộng test mới cho `app/ui`: tham số `giaodien`
  hợp lệ/không hợp lệ, CSS của mỗi phong cách có font nhúng, matplotlib rcParams đổi theo phong cách.
- Chụp 4 trang × 3 phong cách ở 1440 px và ở 1024 px (máy chiếu), xem bằng mắt: không chữ chồng, dấu tiếng Việt
  đúng, μ σ α cùng cỡ với chữ, cảnh báo luôn thấy. Ảnh C thay `app/screenshots/`.

## 9. Để người làm tự quyết

Kích thước chữ cụ thể, khoảng cách, bóng đổ, chuyển động hover; cách bố trí cột trong từng trang miễn giữ thứ tự nội
dung; tên lớp CSS.
