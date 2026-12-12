# Chức năng 4 (tệp CEL → dự đoán) — kế hoạch cài đặt

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Trang "4. Từ tệp CEL đến dự đoán" của ứng dụng demo hiển thị công đoạn 0–8 cho bệnh nhân Te_T của khoá GSE37745/0/0/n_T=5 (kết quả tính sẵn) hoặc một tệp CEL tải lên (khi có R), kèm kiểm nhất quán (f), (g), (h).

**Architecture:** Script R gọi lần lượt các hàm mà `affy::rma` dùng, tự kiểm khớp `affy::rma`, ghi kết quả trung gian của mảng mới ra thư mục (JSON + CSV). Python đóng gói thành `arrays.npz`, áp bảng probe đại diện (công đoạn 6), thay hàng của bệnh nhân trong `ctx.Xt` rồi gọi `core.rerun_key` (công đoạn 7–8). Notebook Kaggle chạy đường này cho 57 bệnh nhân Te_T, ghi `checks.csv`/`summary.json`, nén thành gói mà ứng dụng đọc.

**Tech Stack:** R ≥ 4.3 + Bioconductor (affy, preprocessCore, hgu133plus2cdf, jsonlite); Python của kho (numpy, pandas, streamlit 1.68, matplotlib 3.11); pytest.

**Spec:** `app/cel/DESIGN.md`

## Global Constraints

- Làm trên nhánh `demo-cel` (worktree `D:\KLTN\10_Ma-nguon\demo-cel`); commit tên LuanNT `<23520899@gm.uit.edu.vn>`, không có dòng đồng tác giả; push bằng `-c credential.username=lfreedom2750`.
- Chỉ thêm/sửa tệp khớp `ALLOWED = ("app/*", "tests/test_app_*.py", "requirements-app.txt", "README.md")` của `tests/test_app_acceptance.py`; không sửa `scripts/`, `survey_v2/`.
- Không tải dữ liệu, không chạy RMA trên máy cá nhân: tải RAW và chạy (f), (g), (h) trong notebook Kaggle. Test cục bộ chỉ dùng dữ liệu tổng hợp hoặc tự bỏ qua khi thiếu dữ liệu/R.
- Khoá demo: `("gse37745", split=0, subset=0, n_t="5", k=5)`; Te_T 57 mẫu; tập tham chiếu = mọi tệp CEL của GSE37745 không thuộc Te_T (139 mảng).
- Ngưỡng: (f) max|Δ| ≤ 1e−6; (g) r Pearson ≥ 0,98 mọi bệnh nhân; (h) |Δp| ≤ 0,05 và cùng nhãn ở 0,5 mọi bệnh nhân, |ΔAUROC| ≤ 0,01, panel và γ trùng. Khớp nội bộ: RMA từng bước so với `affy::rma` ≤ 1e−6 (tuyệt đối); PM hiệu chỉnh nền tính lại so với `rma.background.correct` ≤ 1e−6 (tương đối).
- Task 1 (hằng số ngưỡng trong test) phải commit trước khi notebook chạy (g), (h).
- Câu trên trang: "Chỉ GPL570 và GSE37745; tập tham chiếu là bệnh nhân của chính cohort; chưa đánh giá tệp CEL của phòng thí nghiệm khác; xác suất là đầu ra của mô hình, chưa hiệu chuẩn; không phải công cụ chẩn đoán."
- Biến môi trường: `KLTN_DATA_ROOT`, `KLTN_RQ2_RESULTS` (như trang 1–3), `KLTN_CEL_RESULTS` (zip hoặc thư mục gói tính sẵn), `KLTN_CEL_REF` (thư mục tệp CEL tham chiếu cho đường A).

## Review Focus

1. Tệp tải lên không phải CEL của HG-U133 Plus 2.0 (CEL của GPL96, tệp bất kỳ đổi đuôi): báo lỗi rõ, không gọi R, không hiện xác suất.
2. Tệp tải lên là CEL của một bệnh nhân Te_T: kết quả phải trùng gói tính sẵn của bệnh nhân đó (cùng script, cùng tập tham chiếu).
3. Thiếu `KLTN_CEL_RESULTS` hoặc zip hỏng: trang 4 báo lỗi trong trang, trang 1–3 vẫn chạy.
4. `Rscript` không có, lỗi, hoặc chạy quá 15 phút: trang báo lỗi kèm stderr rút gọn, không treo ứng dụng.
5. Gen của không gian gen không có probeset trong bảng probe: dừng với lỗi nêu tên gen (không điền 0 lặng lẽ).

---

### Task 1: Hằng số kiểm chấp nhận và test đọc gói kết quả

**Files:**
- Create: `app/cel/__init__.py` (rỗng), `app/cel/checks.py`
- Test: `tests/test_app_cel.py`

**Interfaces:**
- Produces: `app/cel/checks.py` với `KEY = ("gse37745", 0, 0, "5", 5)`, `TOL_F = 1e-6`, `R_MIN = 0.98`, `DP_MAX = 0.05`, `DAUC_MAX = 0.01`, `TOL_RMA = 1e-6`; `evaluate(checks: pd.DataFrame, auroc_cel: dict, auroc_locked: dict, panels_equal: bool, gamma_equal: bool) -> dict` trả `{"g": bool, "h": bool, "n": int, "r_min": float, "dp_max": float, "label_mismatch": list[str], "dauc": dict}`. Cột của `checks`: `sample_id, r_all, dabs_panel_median, dabs_panel_max, p_mvp_cel, p_mvp_locked, p_to_cel, p_to_locked`.

- [ ] **Step 1: Viết test.** `test_evaluate_pass` (3 bệnh nhân giả, r = 0,99, |Δp| = 0,01 → `g` và `h` True); `test_evaluate_fail_label` (p_locked 0,49, p_cel 0,51 → `h` False, sample nằm trong `label_mismatch`); `test_evaluate_fail_r` (một r = 0,97 → `g` False); `test_thresholds_frozen` (assert từng hằng số bằng đúng giá trị ở Global Constraints); `test_package_summary` đọc `KLTN_CEL_RESULTS` (bỏ qua nếu thiếu): `summary.json` có `f`, `g`, `h`, `n == 57`, và `evaluate(checks.csv, …)` cho cùng `g`, `h` như `summary.json`.
- [ ] **Step 2:** `python -m pytest tests/test_app_cel.py -v` → FAIL (thiếu `app.cel.checks`).
- [ ] **Step 3:** Cài `evaluate` trong `app/cel/checks.py`; nhãn ở ngưỡng 0,5 theo quy tắc `p >= 0.5 → LUSC` cho cả hai nhánh.
- [ ] **Step 4:** Chạy lại → PASS (test gói tự bỏ qua).
- [ ] **Step 5: Commit** `app/cel/__init__.py app/cel/checks.py app/cel/DESIGN.md app/cel/PLAN.md tests/test_app_cel.py` — "Chức năng 4 (QĐ344): ngưỡng (f)–(h) commit trước khi chạy; thiết kế và kế hoạch". Ghi mã commit này vào email 12/12.

### Task 2: Bảng probe đại diện và kiểm (f)

**Files:**
- Create: `app/cel/probe_map.py`
- Test: `tests/test_app_cel.py` (thêm)

**Interfaces:**
- Produces: `parse_series_matrix(path) -> pd.DataFrame` (probe × mẫu), `load_platform_annotation_file(path) -> pd.Series` (probe → symbol), `collapse_probes(expression, symbols) -> pd.DataFrame` — **chép nguyên văn** ba hàm từ `survey_v2/b7_egfr.py` của kho neutral (tag survey-v3.5, `455784a`), ghi nguồn trong docstring; `build_probe_map(expression, symbols) -> pd.DataFrame` cột `probeset, gene` (probe giữ lại của `collapse_probes`); `apply_probe_map(probeset_values: pd.Series, probe_map, genes: np.ndarray) -> np.ndarray` (raise `ValueError` nêu tên gen thiếu); `check_f(probe_map, expression, ds) -> dict` (`max_abs`, `n_samples`, `n_genes`, `passed`).

- [ ] **Step 1: Viết test** trên dữ liệu tổng hợp: `test_build_probe_map_picks_max_variance` (gen G có 2 probe, probe phương sai lớn hơn được chọn; probe có NaN bị bỏ); `test_apply_probe_map_order` (thứ tự ra theo `genes`); `test_apply_probe_map_missing_gene` (`pytest.raises(ValueError, match="GENE_X")`); `test_build_matches_collapse` (`apply_probe_map` trên từng mẫu bằng đúng `collapse_probes(...).loc[mẫu]`, dung sai 0).
- [ ] **Step 2:** Chạy → FAIL.
- [ ] **Step 3:** Cài; `check_f` so trên 169 mẫu của `ds` (từ `load_dataset(root, "gse37745")`) và mọi gen của `ds.genes`.
- [ ] **Step 4:** Chạy → PASS.
- [ ] **Step 5: Commit** — "Chức năng 4: bảng probe đại diện (collapse_probes của bản dựng GEO) và kiểm (f)".

### Task 3: Script R các công đoạn 0–5

**Files:**
- Create: `app/cel/rma_stages.R`, `app/cel/stages_io.py`
- Test: `tests/test_app_cel.py` (thêm)

**Interfaces:**
- Consumes: không.
- Produces: lệnh `Rscript app/cel/rma_stages.R --new <file.CEL> --ref-list <ref.txt> --out <dir> --detail <probesets.txt>`; thoát mã 0 và ghi vào `<dir>`: `stages.json` (`sample`, `sha256_cel`, `n_cells`, `n_pm`, `n_probesets`, `mu`, `sigma`, `alpha`, `m0`, `m_s`, `bg_check_max_rel`, `rma_check_max_abs`, `versions` gồm R/affy/preprocessCore/hgu133plus2cdf), `image.csv` (khoảng 291×291, trung bình khối 4×4 của log₂ cường độ), `hist.csv` (cột `stage, bin_left, bin_right, count, ref_count`; stage ∈ `raw, bg, quantile, log2`), `kde.csv` (`which ∈ {m0, mu, ms}, x, density`), `ref_quantiles.csv`, `probeset.csv` (`probeset, value` 54.675 dòng), `detail.csv` (`probeset, probe, pm_raw, pm_bg, pm_q, pm_log2, probe_effect`). Thoát mã 3 nếu `rma_check_max_abs > 1e-6` hoặc tệp không phải hgu133plus2.
- Produces: `stages_io.pack_sample(out_dir: Path, dest: Path) -> Path` (ghi `<dest>/<sample>/stages.json` + `arrays.npz`), `stages_io.load_sample(path_or_zip: Path, sample_id: str) -> CelStages` (dataclass: `meta: dict`, `image: np.ndarray`, `hist: pd.DataFrame`, `kde: pd.DataFrame`, `ref_quantiles: np.ndarray`, `probeset: pd.Series`, `detail: pd.DataFrame`), `stages_io.list_samples(path_or_zip) -> list[str]`.

- [ ] **Step 1: Viết test Python** `test_pack_load_roundtrip` (thư mục giả đủ tệp → `pack_sample` → `load_sample` cho lại đúng mảng); `test_rscript_smoke` đánh dấu `skipif(shutil.which("Rscript") is None or not os.environ.get("KLTN_CEL_REF"))`: chạy script với 1 tệp mới + 3 tệp tham chiếu → mã 0, `rma_check_max_abs <= 1e-6`.
- [ ] **Step 2:** Chạy → FAIL.
- [ ] **Step 3:** Viết `rma_stages.R`: `ReadAffy(filenames=c(ref, new))`, kiểm `cdfName == "HG-U133_Plus_2"`; `pm()` → `rma.background.correct` → `normalize.quantiles` → `log2` → `subColSummarizeMedianpolish` theo `probeNames`; so cột mới với `exprs(rma(abatch))`. Tham số μ, σ, α, m₀, m_S tính lại trên PM của mảng mới theo `rma_background4.c` (`density(kernel="epanechnikov", bw="nrd0", n=16384)` trên đúng các tập con m₀ → μ → σ → α như `RMA_KDE_uoc_luong_alpha_mu_sigma_da_sua_hinh.pdf` Phần V), rồi so PM hiệu chỉnh theo công thức với đầu ra của thư viện → `bg_check_max_rel`. Hiệu ứng probe trong `detail.csv` lấy từ median polish của probeset đó (`medpolish` của stats trên ma trận log₂ probe × mảng, kiểm giá trị cột mới trùng `subColSummarizeMedianpolish`).
- [ ] **Step 4:** Chạy test Python → PASS (smoke tự bỏ qua cục bộ; chạy thật trong Task 5).
- [ ] **Step 5: Commit** — "Chức năng 4: rma_stages.R (công đoạn 0–5, tự kiểm với affy::rma) và đóng gói kết quả".

### Task 4: Công đoạn 6–8 và kiểm nhất quán

**Files:**
- Create: `app/cel/cel_core.py`
- Test: `tests/test_app_cel.py` (thêm)

**Interfaces:**
- Consumes: `apply_probe_map` (Task 2), `CelStages` (Task 3), `core.load_context`, `core.load_pi`, `core.rerun_key`, `core.MvpContext` (đã có).
- Produces: `with_row(context, sample_id: str, vector: np.ndarray) -> tuple` (bản sao `(ds, ctx, cid, jobs)` với `ctx.Xt` đã thay hàng; không sửa bản gốc); `score_cel(stages: CelStages, probe_map, context, pi, sample_id: str | None) -> CelResult` (dataclass: `gene_vector: np.ndarray`, `run: core.Rerun`, `slot: str`, `p_mvp: float`, `p_to: float`); `sample_id=None` dùng slot = bệnh nhân Te_T đầu tiên theo thứ tự `fewshot_splits.csv`. `consistency(res: CelResult, locked: core.Rerun, ds_vector: np.ndarray, panel_genes: list[str]) -> dict` (các cột của `checks.csv` ở Task 1).

- [ ] **Step 1: Viết test** (cần dữ liệu thật; `skipif` như `tests/test_app_acceptance.py` khi thiếu `KLTN_DATA_ROOT`/`KLTN_RQ2_RESULTS`): `test_with_row_identity` (thay bằng chính vector gốc → điểm hai nhánh trùng `rerun_key` gốc, dung sai 1e−12); `test_with_row_isolated` (thay một hàng bằng vector cộng nhiễu N(0, 0,5) seed 0 → panel, γ, điểm của 56 bệnh nhân khác trùng bản gốc tuyệt đối; điểm của hàng bị thay khác); `test_with_row_no_mutation` (ctx gốc không đổi sau gọi).
- [ ] **Step 2:** Chạy → FAIL (hoặc SKIP cục bộ nếu thiếu dữ liệu: khi đó chạy trong notebook Task 5).
- [ ] **Step 3:** Cài; `score_cel` lấy `p_mvp`, `p_to` từ `run.scores` tại slot.
- [ ] **Step 4:** Chạy → PASS hoặc SKIP có lý do.
- [ ] **Step 5: Commit** — "Chức năng 4: công đoạn 6–8 qua run_arms (thay một hàng, M5) và kiểm nhất quán".

### Task 5: Notebook Kaggle và gói tính sẵn

**Files:**
- Create: `app/cel/kaggle_cel_pipeline.ipynb`

**Interfaces:**
- Consumes: Task 1–4; theo khuôn ô cấu hình của `notebooks/kaggle/kaggle_E7_transfer.ipynb` (`INPUT_V3_DATASET`, `REPO_COMMIT`, clone kho tại commit, `KLTN_DATA_ROOT` dưới `/kaggle/working`).
- Produces: `/kaggle/working/cel_gse37745_split0_subset0_nt5_<commit7>.zip` gồm `<sample>/stages.json`, `<sample>/arrays.npz` cho 57 bệnh nhân, `probe_map.csv` (+ SHA-256), `checks.csv`, `summary.json` (`f`, `g`, `h`, `n`, `auroc_cel`, `auroc_locked`, `raw_sha256`, `n_cel_files`, thời gian chạy), `raw_manifest.csv` (tên tệp CEL, GSM, SHA-256).

- [ ] **Step 1:** Ô cấu hình + cài R/Bioconductor (ghi phiên bản); tải `GSE37745_RAW.tar` từ GEO, SHA-256, giải nén, đối chiếu GSM với 196 mẫu series matrix → in số thiếu (dừng nếu thiếu mẫu Te_T hoặc tham chiếu).
- [ ] **Step 2:** Dựng bảng probe (Task 2), chạy `check_f` → in và ghi; dừng nếu không đạt.
- [ ] **Step 3:** Vòng 57 bệnh nhân: `rma_stages.R` với tập 139 tham chiếu → `pack_sample` → `score_cel` → `consistency`; ghi `checks.csv` dần (chạy tiếp được nếu phiên đứt).
- [ ] **Step 4:** `evaluate` (Task 1) → `summary.json`; chạy `python -m pytest tests/test_app_cel.py -v` với `KLTN_CEL_RESULTS` trỏ vào gói → mọi test PASS hoặc SKIP có lý do (không FAIL). Nén zip.
- [ ] **Step 5: Commit** notebook (đã xoá output) — "Chức năng 4: notebook Kaggle tính sẵn 57 bệnh nhân Te_T và chạy (f)–(h)". Chạy notebook trên Kaggle, tải zip về, ghi kết quả (f)–(h) vào email 12/12.

### Task 6: Trang 4 của ứng dụng

**Files:**
- Create: `app/cel_page.py`
- Modify: `app/app.py` (thêm `"4. Từ tệp CEL đến dự đoán"` vào `PAGES` và nhánh hiển thị; trang 4 không dùng khoá ở thanh bên)
- Test: `tests/test_app_cel.py` (thêm)

**Interfaces:**
- Consumes: `load_sample`, `list_samples` (Task 3); `score_cel`, `consistency` (Task 4); `evaluate` (Task 1).
- Produces: `render(st, data_ctx) -> None` trong `app/cel_page.py`; `run_upload(cel_bytes: bytes, ref_dir: Path, timeout_s: int = 900) -> CelStages` (kiểm đầu tệp và gọi Rscript trong thư mục tạm; raise `CelInputError` cho tệp sai nền tảng, `RuntimeError` kèm 20 dòng cuối stderr khi R lỗi/quá giờ); `r_available() -> tuple[bool, str]`.

- [ ] **Step 1: Viết test** `test_run_upload_rejects_non_cel` (bytes ngẫu nhiên → `CelInputError`, Rscript không được gọi: monkeypatch `subprocess.run` để fail nếu bị gọi); `test_r_available_reason` (không có Rscript → `(False, lý do)`); `test_page_missing_results` dùng `streamlit.testing.v1.AppTest` mở trang 4 khi `KLTN_CEL_RESULTS` không tồn tại → có `st.error`, không exception; `test_page_renders_sample` (bỏ qua nếu thiếu gói) → AppTest chọn bệnh nhân đầu tiên, không exception, có 7 tiêu đề công đoạn ①–⑦⑧ và khung kiểm nhất quán; `test_upload_matches_precomputed` (bỏ qua nếu thiếu R/`KLTN_CEL_REF`/gói) → tải CEL của một bệnh nhân Te_T, vector gen trùng gói ≤ 1e−6 và p hai nhánh trùng ≤ 1e−9.
- [ ] **Step 2:** Chạy → FAIL.
- [ ] **Step 3:** Cài trang theo bố cục ở `app/cel/DESIGN.md` mục 5.5 (matplotlib, `@st.cache_data` cho gói và kết quả chấm điểm); câu cảnh báo đúng Global Constraints; nếu `bg_check_max_rel > 1e-6` ghi dưới ③ rằng đường KDE và μ, σ, α là ước lượng lại, không phải tham số của thư viện; với tệp tải lên, khung kiểm nhất quán thay bằng câu "Không có giá trị gốc để so: tệp không thuộc cohort."; ô tải tệp chỉ hiện khi `r_available()` đúng, ngược lại ghi lý do.
- [ ] **Step 4:** Chạy `python -m pytest tests/test_app_cel.py tests/test_app_acceptance.py -v` → PASS/SKIP có lý do; kiểm (d) của test cũ vẫn đạt. Mở `python -m streamlit run app/app.py` với gói thật, xem trang 4 cho 2 bệnh nhân (một LUAD, một LUSC).
- [ ] **Step 5: Commit** — "Chức năng 4: trang Từ tệp CEL đến dự đoán, tính sẵn và tải tệp lên".

### Task 7: Tài liệu và cổng 12/12

**Files:**
- Modify: `README.md` (mục Demo: Chức năng 4, biến `KLTN_CEL_RESULTS`/`KLTN_CEL_REF`, cài R + `BiocManager::install(c("affy","preprocessCore","hgu133plus2cdf"))`, lệnh chạy test), `requirements-app.txt` (chỉ thêm nếu Task 6 cần gói Python mới)

- [ ] **Step 1:** Viết mục README; chạy lại toàn bộ `python -m pytest tests/test_app_cel.py tests/test_app_acceptance.py -v` → không FAIL.
- [ ] **Step 2: Commit** — "Chức năng 4: README và hướng dẫn cài R".
- [ ] **Step 3: Cổng 18:00 12/12.** Đạt (f), (g), (h) và test chạy một lệnh → hỏi sinh viên trước khi gộp `demo-cel` vào `demo` và push; không đạt → giữ nhánh, báo trong email 12/12. Nếu tối 11/12 (g) chưa đạt: dừng Task 6–7.
