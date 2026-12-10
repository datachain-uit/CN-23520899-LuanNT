# Giao diện A / B / C (mặc định C) — kế hoạch thực hiện

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thay giao diện Streamlit mặc định (tối, đơn sơ) của cả 4 trang bằng ba phong cách sáng A · Atlas / B · Journal / C · Lab dashboard, mặc định C, đổi bằng icon ở góc, chạy không cần mạng.

**Architecture:** Gói mới `app/ui/` giữ token của ba phong cách, sinh CSS (font nhúng base64) chèn bằng `st.html`, đặt rcParams matplotlib theo phong cách, và cung cấp vài thành phần HTML nhỏ (huy hiệu, thanh quy trình, đầu trang). `app/app.py` và `app/cel_page.py` gọi các hàm này; mọi phần tử Streamlit mà test dựa vào (`st.warning`, `st.metric`, `st.subheader`/`st.markdown` có ①–⑦) giữ nguyên.

**Tech Stack:** Streamlit 1.68.0, matplotlib 3.11, fontTools 4.63 (cắt font, chỉ lúc dựng), pytest + `streamlit.testing.v1.AppTest`.

**Spec:** `app/ui/DESIGN.md`

## Global Constraints

- Chỉ tạo/sửa tệp khớp `app/*`, `tests/test_app_*.py`, `requirements-app.txt`, `README.md` (kiểm (d)); không sửa `scripts/`, `survey_v2/`.
- Không đổi con số, phép tính, `core.DISCLAIMER`, `app/core.py`, `app/cel/*.py`; màu và font của hình chỉ sửa ở `app/app.py` và `app/cel_page.py`.
- Mặc định C; tham số URL `giaodien` ∈ {a, b, c}, giá trị khác → c.
- Font: Be Vietnam Pro 400/500/600/700, JetBrains Mono 400/500, Source Serif 4 600 (B), Inter chỉ tập con Hy Lạp + ký hiệu toán; tự lưu trong `app/ui/fonts/`, kèm OFL; không tải gì lúc chạy app.
- Màu chuỗi 1 / 2: A `#00939e` / `#e8590c`; B `#2f5c9e` / `#c8553d`; C `#4338ca` / `#e8590c`; xám `#98a2b3`. Nhấn giao diện: A `#0f7c85`, B `#1d3557`, C `#4338ca`.
- Icon: Material Symbols Rounded mà Streamlit 1.68 đóng gói (`@font-face` tên `Material Symbols Rounded` trong CSS của Streamlit); `:material/…:` trong chữ Streamlit.
- Commit với `git -c user.name=LuanNT -c user.email=23520899@gm.uit.edu.vn commit`, không dòng đồng tác giả; không push khi chưa hỏi.
- Test chạy với `PYTHONUTF8=1`, `KLTN_DATA_ROOT=D:/KLTN/20_Du-lieu/experiment-data-v3`, `KLTN_RQ2_RESULTS=D:/KLTN/31_Ket-qua-zip/rq2_mvp_1b7c021_results.zip`, `--basetemp=<scratchpad>/pt -p no:cacheprovider`.

## Review Focus

1. Chạy app không có mạng: font và icon vẫn hiện (không `@import` URL ngoài trong CSS sinh ra). → test `test_css_has_no_remote_urls` (Task 2).
2. Tham số `giaodien` rác (`?giaodien=zz`, `?giaodien=A`) không làm app lỗi và rơi về C. → `test_theme_from_query` (Task 2) và `test_app_each_theme_runs` (Task 4).
3. Ký tự tiếng Việt và Hy Lạp có trong font đã cắt (không rơi về font hệ thống). → `test_font_coverage` (Task 1).
4. Đổi phong cách không làm đổi số: trang 2, 3 vẫn hiện cùng AUROC/P(LUSC). → `test_app_each_theme_runs` so metric giữa a và c (Task 4).
5. Cảnh báo chẩn đoán vẫn là phần tử `st.warning` đầu tiên ở mọi phong cách. → `test_app_each_theme_runs` (Task 4).

---

### Task 1: Font tự lưu, cắt tập con

**Files:**
- Create: `app/ui/build_fonts.py` (chạy một lần; tải từ `https://raw.githubusercontent.com/google/fonts/main/ofl/`)
- Create: `app/ui/fonts/` (sinh ra: `BeVietnamPro-{400,500,600,700}.woff`, `.ttf` cùng tên; `JetBrainsMono-{400,500}.woff/.ttf`; `SourceSerif4-600.woff/.ttf`; `InterGreek-{400,600}.woff/.ttf`; `OFL.txt` gộp bốn giấy phép; `fonts.json` ghi nguồn URL + SHA-256 tệp gốc)
- Test: `tests/test_app_ui.py`

**Interfaces:**
- Produces: `app/ui/fonts/<Family>-<weight>.woff` và `.ttf`; `fonts.json` = `{"files": [{"family", "weight", "woff", "ttf", "source_url", "source_sha256"}]}`.

- [ ] **Step 1: Test phủ ký tự (viết trước)**

```python
VI = "ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹĂÂĐÊÔƠƯ"
GREEK = "μσαγπΔ"
def test_font_coverage():
    from fontTools.ttLib import TTFont
    d = UI / "fonts"
    for w in (400, 500, 600, 700):
        cmap = TTFont(d / f"BeVietnamPro-{w}.ttf").getBestCmap()
        assert all(ord(ch) in cmap for ch in VI + "ABCabc0123456789₂")
    for w in (400, 600):
        cmap = TTFont(d / f"InterGreek-{w}.ttf").getBestCmap()
        assert all(ord(ch) in cmap for ch in GREEK)
    for w in (400, 500):
        assert all(ord(ch) in TTFont(d / f"JetBrainsMono-{w}.ttf").getBestCmap() for ch in "GSM_0123456789e-.")
    assert (d / "OFL.txt").read_text(encoding="utf-8").count("SIL OPEN FONT LICENSE") >= 4
```

(`₂` không có trong Be Vietnam Pro thì chuyển `₂` sang tập Inter Greek và sửa test — ghi Ruling.)

- [ ] **Step 2: Chạy, mong đợi FAIL** — `pytest tests/test_app_ui.py::test_font_coverage` → FileNotFoundError.
- [ ] **Step 3: Viết `build_fonts.py`** — tải, `varLib.instancer.instantiateVariableFont` cho JetBrains Mono (wght 400, 500), Source Serif 4 (wght 600, opsz 20), Inter (wght 400, 600, opsz 14); `fontTools.subset` với unicodes Basic Latin + Latin-1 + Latin Extended-A/B + Latin Extended Additional (U+1E00–1EFF) + U+0300–036F + U+2000–206F + U+2080–208F + U+2190–21FF + U+2200–22FF (Be Vietnam Pro, JetBrains Mono, Source Serif) và U+0370–03FF + U+2200–22FF + U+00B1,00D7 (Inter Greek); lưu `.ttf` và `flavor="woff"` (không cần brotli). Chạy `python app/ui/build_fonts.py`.
- [ ] **Step 4: Chạy test, mong đợi PASS.** Tổng `app/ui/fonts/*.woff` < 600 KB (in ra).
- [ ] **Step 5: Commit** — `git add app/ui/build_fonts.py app/ui/fonts tests/test_app_ui.py app/ui/DESIGN.md app/ui/PLAN.md` — "Giao diện: font tự lưu (Be Vietnam Pro, JetBrains Mono, Source Serif 4, Inter Hy Lạp), cắt tập con, OFL".

### Task 2: Token phong cách, CSS, matplotlib

**Files:**
- Create: `app/ui/__init__.py`, `app/ui/themes/base.css`, `app/ui/themes/a.css`, `app/ui/themes/b.css`, `app/ui/themes/c.css`
- Test: `tests/test_app_ui.py`

**Interfaces:**
- Produces:
  - `THEMES: dict[str, Theme]`, `Theme` dataclass(frozen) với `key, label, accent, series1, series2, gray, text, muted, bg, surface, sidebar, border, heading_font`.
  - `theme_from_query(value: str | None) -> str` (a/b/c, mặc định "c", không phân biệt hoa/thường? — **không**: chỉ chữ thường hợp lệ, khác → "c").
  - `css(key: str) -> str` — `@font-face` base64 cho mọi font + `:root{--accent…}` từ token + nội dung `base.css` + `<key>.css`.
  - `mpl_style(key: str) -> dict` — rcParams (font.family list `["Be Vietnam Pro", "Inter Greek"]`, màu chữ, lưới, `axes.prop_cycle` = [series1, series2]); đăng ký TTF vào `font_manager` một lần.
  - `apply(st, key: str) -> None` — `st.html("<style>" + css(key) + "</style>")` và `matplotlib.rcParams.update(mpl_style(key))`.

- [ ] **Step 1: Test (viết trước)**

```python
def test_theme_from_query():
    from app import ui
    assert ui.theme_from_query(None) == "c"
    assert [ui.theme_from_query(v) for v in ("a", "b", "c")] == ["a", "b", "c"]
    assert ui.theme_from_query("zz") == "c" and ui.theme_from_query("A") == "c"

def test_css_per_theme():
    from app import ui
    for k, accent in (("a", "#0f7c85"), ("b", "#1d3557"), ("c", "#4338ca")):
        s = ui.css(k)
        assert accent in s and "@font-face" in s and "Be Vietnam Pro" in s and "base64," in s

def test_css_has_no_remote_urls():
    from app import ui
    import re
    assert not re.search(r"url\(\s*['\"]?https?:", ui.css("c")) and "@import" not in ui.css("c")

def test_mpl_style():
    from app import ui
    r = ui.mpl_style("b")
    assert r["font.family"][0] == "Be Vietnam Pro"
    assert [c["color"] for c in r["axes.prop_cycle"]][:2] == ["#2f5c9e", "#c8553d"]
```

- [ ] **Step 2: Chạy, mong đợi FAIL** (ImportError `app.ui`).
- [ ] **Step 3: Viết `app/ui/__init__.py` và bốn tệp CSS.** `base.css` dùng biến `--accent --series1 --bg --surface --sidebar --border --text --muted --radius --heading-font`, nhắm `[data-testid="stAppViewContainer"]`, `[data-testid="stSidebar"]`, `[data-testid="stMetric"]`, `[data-testid="stAlert"]`, `h1,h2,h3`, `code`; lớp riêng `.ui-badge .ui-stepper .ui-step .ui-card .ui-header .ms` (`.ms{font-family:'Material Symbols Rounded';font-feature-settings:'liga'}`). `a.css`: dải gradient đầu trang; `b.css`: tiêu đề serif, khối gạch trên 2px, `.ui-figcap`; `c.css`: thẻ bo 12px, bóng `0 1px 2px rgba(16,24,40,.05)`.
- [ ] **Step 4: Chạy test, PASS.**
- [ ] **Step 5: Commit** — "Giao diện: token ba phong cách, CSS sinh từ token với font nhúng, rcParams matplotlib".

### Task 3: Thành phần nhỏ

**Files:**
- Modify: `app/ui/__init__.py`
- Test: `tests/test_app_ui.py`

**Interfaces:**
- Produces:
  - `badge(text: str, kind: str = "ok") -> str` — HTML `<span class="ui-badge ui-badge--{kind}"><span class="ms">{icon}</span>{text}</span>`; kind ∈ ok (`check_circle`), warn (`warning`), err (`error`), info (`info`); kind khác → ValueError.
  - `STEPS: tuple[tuple[str, str, str], ...]` = (("①", "CEL", "description"), ("②", "CDF", "grid_on"), ("③", "Nền", "blur_on"), ("④", "Phân vị", "equalizer"), ("⑤", "Polish", "tune"), ("⑥", "Gen", "genetics"), ("⑦⑧", "Dự đoán", "insights")).
  - `stepper(active: int | None = None) -> str` — HTML 7 ô `<a class="ui-step" href="#buoc-{i}">`, ô `active` có lớp `is-active`.
  - `anchor(i: int) -> str` — `<div id="buoc-{i}"></div>`.
  - `header(title: str, sub: str) -> str` — `<div class="ui-header"><h1>…</h1><div class="ui-sub">…</div></div>` (escape HTML).
  - `theme_switcher(st, current: str) -> str` — `st.popover(":material/palette:")` chứa 3 `st.button` (nhãn "A · Atlas" …, `type="primary"` cho cái đang chọn); bấm → `st.query_params["giaodien"]=k`, `st.session_state["giaodien"]=k`, `st.rerun()`; trả key hiện hành.
  - `PAGE_ICONS = (":material/bar_chart:", ":material/replay:", ":material/person_search:", ":material/biotech:")`.

- [ ] **Step 1: Test (viết trước)**

```python
def test_badge_has_icon_and_text():
    from app import ui
    h = ui.badge("khớp affy::rma", "ok")
    assert "check_circle" in h and "khớp affy::rma" in h and "ui-badge--ok" in h
    with pytest.raises(ValueError): ui.badge("x", "green")

def test_stepper_and_anchor():
    from app import ui
    h = ui.stepper(active=2)
    for mark, _, icon in ui.STEPS: assert mark in h and icon in h
    assert h.count('class="ui-step') == 7 and 'is-active' in h and 'href="#buoc-2"' in h
    assert ui.anchor(2) == '<div id="buoc-2"></div>'

def test_header_escapes():
    from app import ui
    assert "&lt;b&gt;" in ui.header("<b>", "x")
```

- [ ] **Step 2: FAIL** → **Step 3: viết** → **Step 4: PASS** → **Step 5: Commit** "Giao diện: huy hiệu, thanh quy trình, đầu trang, nút đổi phong cách".

### Task 4: Nối vào `app/app.py` (trang 1–3, thanh bên)

**Files:**
- Modify: `app/app.py`
- Test: `tests/test_app_ui.py`

**Interfaces:**
- Consumes: Task 2–3.
- Produces: `st.session_state["giaodien"]`; trang 4 đọc được phong cách hiện hành qua `ui.current()` (thêm vào `app/ui/__init__.py`: `current() -> str` = session_state hoặc `theme_from_query(st.query_params.get("giaodien"))`).

- [ ] **Step 1: Test (viết trước)**

```python
@pytest.mark.parametrize("page", ["1", "2", "3"])
def test_app_each_theme_runs(page):
    _need_real()
    from streamlit.testing.v1 import AppTest
    metrics = {}
    for theme in ("a", "c", "zz"):
        at = AppTest.from_file(str(REPO / "app" / "app.py"), default_timeout=300)
        for k, v in {"cohort": "gse37745", "n_t": "5", "k": "5", "split": "0", "subset": "0", "trang": page, "chay": "1", "giaodien": theme}.items():
            at.query_params[k] = v
        at.run()
        assert not at.exception, at.exception
        assert at.warning[0].value == core.DISCLAIMER
        metrics[theme] = [(m.label, m.value) for m in at.metric]
    assert metrics["a"] == metrics["c"] == metrics["zz"]
```

- [ ] **Step 2: Chạy** — có thể PASS ngay vì app chưa đọc `giaodien` (test này là chốt chặn hồi quy); ghi nhận, vẫn giữ.
- [ ] **Step 3: Sửa `app.py`:** sau `set_page_config` (thêm `page_icon=":material/genetics:"`): `theme = ui.current(); ui.apply(st, theme)`; hàng đầu `left, right = st.columns([12, 1])`, `left.html(ui.header("MVP so với target-only trên tập huấn luyện ít mẫu", "Phân loại LUAD/LUSC · minh hoạ RQ2"))`, `with right: ui.theme_switcher(st, theme)`; giữ `st.warning(core.DISCLAIMER)` ngay dưới (vẫn là warning đầu tiên); bỏ `st.title` (thay bằng header — kiểm không test nào đọc `at.title`). Thanh bên: khối thương hiệu HTML (`genetics`, "MVP · RQ2", một dòng tên đề tài) trên `st.header("Khoá")`; `st.radio("Trang", PAGES, format_func=lambda p: f"{ui.PAGE_ICONS[PAGES.index(p)]} {p}")`; cuối thanh bên ô "Khoá đang xem" (markdown). Trang 1: vẽ cohort chọn bằng `series1` dày 2, các cohort khác `gray` dày 1.2, nhãn tên cohort ở cuối đường (`ax.annotate`), bỏ legend; trục và lưới theo rcParams.
- [ ] **Step 4: Chạy `pytest tests/test_app_ui.py tests/test_app_acceptance.py`** → PASS (gồm (d), (e)).
- [ ] **Step 5: Mở app ở `?trang=1&giaodien=c`, `a`, `b` trên trình duyệt (preview `demo-cel-app`, thêm `--theme.base light` vào launch.json), chụp và xem bằng mắt.** Sửa CSS nếu chồng chữ.
- [ ] **Step 6: Commit** "Giao diện: trang 1–3 và thanh bên theo phong cách, nút đổi A/B/C".

### Task 5: Trang 4

**Files:**
- Modify: `app/cel_page.py`
- Test: `tests/test_app_cel.py` (thêm), giữ `test_page_renders_sample` không đổi

**Interfaces:**
- Consumes: `ui.stepper`, `ui.anchor`, `ui.badge`, `ui.THEMES[ui.current()]`.

- [ ] **Step 1: Test (viết trước)**

```python
@pytest.mark.parametrize("theme", ["a", "b", "c"])
def test_page4_themes(fake_package, monkeypatch, theme):
    pytest.importorskip("streamlit", reason="cần streamlit (requirements-app.txt)")
    from streamlit.testing.v1 import AppTest
    root, ids = fake_package
    monkeypatch.setenv("KLTN_CEL_RESULTS", str(root))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=600)
    at.query_params["trang"] = "4"; at.query_params["giaodien"] = theme
    at.run()
    assert not at.exception, at.exception
    html = " ".join(getattr(e, "proto", None) and str(e.proto) or "" for e in at.main)
    assert "ui-stepper" in html and 'id="buoc-3"' in html
```

(Nếu `at.main` không cho đọc nội dung `st.html`, đổi sang kiểm `ui.stepper` được gọi bằng monkeypatch đếm lời gọi — ghi Ruling.)

- [ ] **Step 2: FAIL** (chưa có stepper).
- [ ] **Step 3: Sửa `cel_page.py`:** sau radio nguồn: `st.html(ui.stepper())`; trước mỗi `st.subheader("① …")` … `"⑦–⑧ …"`: `st.html(ui.anchor(i))`; màu hình dùng `T = ui.THEMES[ui.current()]` (`T.series1` cho "sau"/MVP, `T.gray` cho "trước", `T.series2` cho target-only); thay caption kiểm bằng `st.html(ui.badge(...))` + giữ caption cũ (test không đọc caption, nhưng giữ chữ cho người đọc); khung "Kiểm nhất quán" giữ `st.subheader` + `st.metric`.
- [ ] **Step 4: PASS** `pytest tests/test_app_cel.py tests/test_app_ui.py`.
- [ ] **Step 5: Xem trang 4 ở ba phong cách trên trình duyệt (gói thật `cel_batch/pkg` nếu lô xong, không thì gói giả).**
- [ ] **Step 6: Commit** "Giao diện: trang 4 với thanh quy trình, neo công đoạn, màu hình theo phong cách".

### Task 6: Lệnh chạy, README, ảnh

**Files:**
- Create: `app/run_demo.ps1` (đặt biến môi trường nếu chưa có thì báo; `python -m streamlit run app/app.py --theme.base light`)
- Modify: `README.md` (mục Demo: lệnh mới, `?giaodien=a|b|c`, font OFL trong `app/ui/fonts`), `app/screenshots/` (thay 3 ảnh bằng ảnh C, thêm `4_cel.jpg`, thêm `giaodien_a.jpg`, `giaodien_b.jpg`)
- Test: toàn bộ

- [ ] **Step 1:** viết `run_demo.ps1`, sửa README.
- [ ] **Step 2:** chụp ảnh qua preview (1440 px) — 4 trang C + trang 4 ở A, B; chụp thêm 1024 px trang 4 C để xem máy chiếu.
- [ ] **Step 3:** `pytest tests/test_app_*.py` → toàn bộ đạt (mong đợi 34 + số test mới đạt, 4 bỏ qua như trước).
- [ ] **Step 4: Commit** "Giao diện: lệnh chạy sáng, README, ảnh màn hình mới".
