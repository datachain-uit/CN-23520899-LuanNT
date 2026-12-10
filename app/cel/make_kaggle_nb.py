"""Sinh app/cel/kaggle_cel_pipeline.ipynb (không output): python app/cel/make_kaggle_nb.py app/cel/kaggle_cel_pipeline.ipynb. Sửa notebook ở đây, không sửa tay."""
import json
import sys

MD0 = """# Kaggle — Chức năng 4 (QĐ344): từ tệp CEL đến dự đoán, khoá GSE37745 / lần chia 0 / tập con 0 / n_T = 5 / k = 5

Thiết kế: `app/cel/DESIGN.md`; kế hoạch: `app/cel/PLAN.md` (Task 5). Ngưỡng (f), (g), (h) ở `app/cel/checks.py`, commit trước khi chạy.

## Mỗi phiên
1. Add Input: **experiment-data-v3** (bản 29/10 sau QC) và dataset chứa **rq2_mvp_1b7c021_results.zip** (kết quả RQ2 đã khoá).
2. Ô cấu hình: `REPO_COMMIT` (commit đã push của nhánh `demo-cel`), đường dẫn Input.
3. Settings: Internet **On**. Save Version → Save & Run All (khoảng 3–5 giờ; chạy tiếp được: thêm output của phiên trước vào `RESUME_INPUT`).
4. Output: `/kaggle/working/cel_gse37745_split0_subset0_nt5_<commit7>.zip` → lưu thành Dataset `kltn-cel-demo`; tải về máy và đặt `KLTN_CEL_RESULTS`.

Các bước: cài R (micromamba, bioconda) → tải GSE37745_RAW.tar, series matrix, GPL570.annot.gz từ GEO (ghi SHA-256) → (f) → RMA từng bước cho 57 bệnh nhân Te_T với 139 mảng tham chiếu → (g), (h) → pytest trên gói → zip.
"""

CONFIG = """from pathlib import Path
import concurrent.futures as cf, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile
import pandas as pd

REPO_URL = 'https://github.com/datachain-uit/CN-23520899-LuanNT.git'
REPO_BRANCH = 'demo-cel'
REPO_COMMIT = None                 # BẮT BUỘC: commit đã push của demo-cel
INPUT_V3_DATASET = Path('/kaggle/input/experiment-data-v3')
RQ2_RESULTS = Path('/kaggle/input/kltn-rq2-mvp/rq2_mvp_1b7c021_results.zip')   # sửa theo panel Input
RESUME_INPUT = None                # Input chứa zip của phiên trước (chạy tiếp), hoặc None
N_PARALLEL = 3                     # số lần RMA chạy song song (mỗi lần khoảng 6–8 GB RAM)
R_TIMEOUT_S = 3600

GEO = 'https://ftp.ncbi.nlm.nih.gov/geo'
URLS = {'raw': f'{GEO}/series/GSE37nnn/GSE37745/suppl/GSE37745_RAW.tar',
        'series': f'{GEO}/series/GSE37nnn/GSE37745/matrix/GSE37745_series_matrix.txt.gz',
        'annot': f'{GEO}/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz'}
REPO_DIR = Path('/tmp/CN-23520899-LuanNT')
WORK_ROOT = Path('/kaggle/working/kltn_data')
GEO_DIR = Path('/tmp/geo')
CEL_DIR = GEO_DIR / 'cel'
PKG = Path('/kaggle/working/cel_pkg')
STAGE_TMP = Path('/tmp/cel_stages')
MAMBA_DIR = Path('/tmp/micromamba')
R_ENV = Path('/tmp/r_env')
MICROMAMBA_URL = 'https://micro.mamba.pm/api/micromamba/linux-64/latest'
CONDA_PACKAGES = ['r-base>=4.3', 'r-jsonlite', 'r-biocmanager', 'bioconductor-affy', 'bioconductor-preprocesscore', 'bioconductor-hgu133plus2cdf',
                  'compilers', 'make']   # compilers + make: dựng lại preprocessCore không đa luồng (ô cài R)
T0 = time.time()
assert REPO_COMMIT, 'Điền REPO_COMMIT (commit đã push của demo-cel)'
"""

CLONE = """# Clone đúng commit đã push; liên kết dữ liệu; biến môi trường.
if REPO_DIR.exists(): shutil.rmtree(REPO_DIR)
subprocess.run(['git', 'clone', '--quiet', '--branch', REPO_BRANCH, REPO_URL, str(REPO_DIR)], check=True)
subprocess.run(['git', 'checkout', '--quiet', REPO_COMMIT], cwd=REPO_DIR, check=True)
commit_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_DIR, text=True).strip()
assert subprocess.check_output(['git', 'branch', '-r', '--contains', 'HEAD'], cwd=REPO_DIR, text=True).strip(), f'{commit_hash} chưa có trên remote'
WORK_ROOT.mkdir(parents=True, exist_ok=True)
for folder in ('experiment-data-perm', 'experiment-data-geo-target', 'split_manifests'):
    link = WORK_ROOT / folder
    if not link.exists(): link.symlink_to(INPUT_V3_DATASET / folder, target_is_directory=True)
assert RQ2_RESULTS.exists(), f'Không thấy {RQ2_RESULTS}'
os.environ.update({'KLTN_DATA_ROOT': str(WORK_ROOT), 'KLTN_RQ2_RESULTS': str(RQ2_RESULTS), 'PYTHONUTF8': '1'})
sys.path.insert(0, str(REPO_DIR))
os.chdir(REPO_DIR)
from app import core
from app.cel import cel_core as CC, checks as K, probe_map as P, stages_io as S
print('COMMIT', commit_hash)
"""

R_SETUP = """# Cài R + affy, preprocessCore, hgu133plus2cdf bằng micromamba (conda-forge + bioconda).
micromamba = MAMBA_DIR / 'bin' / 'micromamba'
if not (R_ENV / 'bin' / 'Rscript').exists():
    MAMBA_DIR.mkdir(parents=True, exist_ok=True)
    archive_mm = MAMBA_DIR / 'micromamba.tar.bz2'
    urllib.request.urlretrieve(MICROMAMBA_URL, archive_mm)
    with tarfile.open(archive_mm) as tar:
        tar.extract('bin/micromamba', MAMBA_DIR)
    os.chmod(micromamba, 0o755)
    subprocess.run([str(micromamba), 'create', '--yes', '--quiet', '--prefix', str(R_ENV), '--override-channels', '--channel', 'conda-forge',
                    '--channel', 'bioconda', *CONDA_PACKAGES], check=True, env={**os.environ, 'MAMBA_ROOT_PREFIX': str(MAMBA_DIR)})
RSCRIPT = str(R_ENV / 'bin' / 'Rscript')
R_ENVVARS = {k: v for k, v in os.environ.items() if k not in ('LD_LIBRARY_PATH', 'R_HOME', 'PYTHONPATH')}
R_ENVVARS['PATH'] = f"{R_ENV / 'bin'}:{R_ENVVARS['PATH']}"
# preprocessCore của bioconda bật pthread; trên Kaggle pthread_create trả 22 (EINVAL) trong rma.background.correct.
# Dựng lại từ mã nguồn với --disable-threading (affy gọi hàm C của preprocessCore lúc chạy nên không cần dựng lại affy).
SMOKE = 'm <- matrix(rexp(4000, 0.01) + 50, 1000, 4); invisible(preprocessCore::rma.background.correct(m)); invisible(preprocessCore::normalize.quantiles(m)); cat("preprocessCore OK\\n")'
smoke = subprocess.run([RSCRIPT, '-e', SMOKE], capture_output=True, text=True, env=R_ENVVARS)
if smoke.returncode != 0:
    print('preprocessCore đa luồng lỗi, dựng lại không đa luồng:', smoke.stderr[-300:])
    r = subprocess.run([RSCRIPT, '-e', 'BiocManager::install("preprocessCore", configure.args="--disable-threading", force=TRUE, update=FALSE, ask=FALSE)'],
                       capture_output=True, text=True, env=R_ENVVARS)
    print(r.stderr[-1500:])
    smoke = subprocess.run([RSCRIPT, '-e', SMOKE], capture_output=True, text=True, env=R_ENVVARS)
print(smoke.stdout, smoke.stderr[-500:])
assert smoke.returncode == 0, 'preprocessCore vẫn lỗi sau khi dựng lại'
print(subprocess.run([RSCRIPT, '-e', 'for (p in c("affy","preprocessCore","hgu133plus2cdf","jsonlite")) cat(p, as.character(packageVersion(p)), "\\\\n")'],
                     capture_output=True, text=True, env=R_ENVVARS).stdout)
"""

DOWNLOAD = """# Tải từ GEO một lần, ghi SHA-256; giải nén CEL; đối chiếu GSM với 196 mẫu của series matrix.
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

GEO_DIR.mkdir(parents=True, exist_ok=True)
files = {}
for key, url in URLS.items():
    dest = GEO_DIR / url.rsplit('/', 1)[1]
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    files[key] = {'file': dest.name, 'url': url, 'bytes': dest.stat().st_size, 'sha256': sha256(dest)}
    print(key, files[key])
if not CEL_DIR.exists():
    CEL_DIR.mkdir(parents=True)
    with tarfile.open(GEO_DIR / 'GSE37745_RAW.tar') as tar:
        tar.extractall(CEL_DIR)
cel_by_gsm = {}
for f in sorted(CEL_DIR.iterdir()):
    if f.name.upper().endswith(('.CEL', '.CEL.GZ')):
        cel_by_gsm[f.name.split('_')[0].split('.')[0]] = f
expr_sm, meta_sm, _ = P.parse_series_matrix(GEO_DIR / 'GSE37745_series_matrix.txt.gz')
missing = sorted(set(meta_sm.index) - set(cel_by_gsm))
print('CEL:', len(cel_by_gsm), '| mẫu series matrix:', len(meta_sm), '| thiếu CEL:', missing)
manifest = [{'gsm': g, 'file': p.name, 'sha256': sha256(p)} for g, p in sorted(cel_by_gsm.items())]
"""

CHECK_F = """# (f): bảng probe dựng lại từ series matrix tải về phải trùng bảng đã commit và trùng tệp biểu hiện của bản dựng.
from survey_v2.data import load_dataset
symbols = P.load_platform_annotation_file(GEO_DIR / 'GPL570.annot.gz')
pmap_new = P.build_probe_map(expr_sm[P.luad_lusc_samples(meta_sm)], symbols)
pmap = CC.load_probe_map()
same_map = pmap_new.reset_index(drop=True).equals(pmap.reset_index(drop=True))
ds_full = load_dataset(WORK_ROOT, 'gse37745', gene_space=None)
check_f = {**P.check_f(pmap, expr_sm, ds_full), 'same_as_committed_map': bool(same_map)}
print('(f)', check_f)
assert check_f['passed'] and same_map, '(f) không đạt: dừng (QĐ344)'
"""

CONTEXT = """# Khoá demo: bản khoá (chạy lại bằng run_arms), Te_T, tập tham chiếu, probeset chi tiết (gen của hai panel ở mọi k).
cohort, split, subset, n_t, k = K.KEY
context = core.load_context(cohort)
pi = core.load_pi(cohort, context[1])
locked = core.rerun_key(cohort, split, subset, n_t, k, context=context, pi=pi)
te = [str(s) for s in locked.scores.sample_id]
assert len(te) == 57, len(te)
assert not set(te) - set(cel_by_gsm), f'thiếu CEL của Te_T: {sorted(set(te) - set(cel_by_gsm))}'
ref_files = [str(cel_by_gsm[g]) for g in sorted(cel_by_gsm) if g not in set(te)]
print('Te_T', len(te), '| tham chiếu', len(ref_files))
detail_genes = set()
for kk in core.K_GRID:
    r = core.rerun_key(cohort, split, subset, n_t, kk, context=context, pi=pi)
    detail_genes |= set(CC.panel_genes(r))
detail_ps = pmap[pmap.gene.isin(detail_genes)].probeset.tolist()
STAGE_TMP.mkdir(parents=True, exist_ok=True)
(STAGE_TMP / 'ref.txt').write_text('\\n'.join(ref_files), encoding='utf-8')
(STAGE_TMP / 'detail.txt').write_text('\\n'.join(detail_ps), encoding='utf-8')
print('probeset chi tiết', len(detail_ps), 'cho', len(detail_genes), 'gen')
if RESUME_INPUT:
    for z in sorted(Path(RESUME_INPUT).rglob('cel_gse37745_*.zip')):
        with zipfile.ZipFile(z) as zf: zf.extractall(PKG.parent)
        print('khôi phục', z)
"""

RMA = """# Công đoạn 0–5: rma_stages.R cho từng bệnh nhân Te_T (song song N_PARALLEL), bỏ qua mẫu đã có trong gói.
PKG.mkdir(parents=True, exist_ok=True)
def run_one(gsm):
    if (PKG / gsm / 'arrays.npz').exists():
        return gsm, 0, 0.0, ''
    out = STAGE_TMP / gsm
    t = time.time()
    r = subprocess.run([RSCRIPT, 'app/cel/rma_stages.R', '--new', str(cel_by_gsm[gsm]), '--ref-list', str(STAGE_TMP / 'ref.txt'),
                        '--out', str(out), '--detail', str(STAGE_TMP / 'detail.txt')], capture_output=True, text=True, env=R_ENVVARS,
                       timeout=R_TIMEOUT_S)
    if r.returncode == 0:
        meta = json.loads((out / 'stages.json').read_text(encoding='utf-8'))
        meta['sha256_cel'] = sha256(cel_by_gsm[gsm])
        (out / 'stages.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
        S.pack_sample(out, PKG)
        shutil.rmtree(out, ignore_errors=True)
    return gsm, r.returncode, time.time() - t, r.stderr[-1500:]

rma_log = []
first = run_one(te[0])                         # chạy thử một bệnh nhân trước: lỗi của script R lộ ngay, không mất 57 lần chạy
print(first[0], 'exit', first[1], f'{first[2] / 60:.1f} phút', first[3])
assert first[1] == 0, f'rma_stages.R lỗi ở {first[0]} (mã {first[1]}): sửa trước khi chạy cả Te_T'
rma_log.append({'gsm': first[0], 'exit': first[1], 'seconds': round(first[2], 1)})
with cf.ThreadPoolExecutor(N_PARALLEL) as ex:
    for gsm, code, sec, err in ex.map(run_one, te[1:]):
        rma_log.append({'gsm': gsm, 'exit': code, 'seconds': round(sec, 1)})
        print(gsm, 'exit', code, f'{sec / 60:.1f} phút', err if code else '')
bad = [r for r in rma_log if r['exit'] != 0]
print('RMA lỗi:', bad)
"""

SCORE = """# Công đoạn 6–8 và kiểm nhất quán cho từng bệnh nhân; (g), (h); summary.json.
from sklearn.metrics import roc_auc_score
ds, ctx = context[0], context[1]
row_of = {str(s): i for i, s in enumerate(ds.sample_ids)}
rows, panels_equal, gamma_equal, rma_max, bg_max = [], True, True, 0.0, 0.0
for gsm in te:
    if not (PKG / gsm / 'arrays.npz').exists():
        continue
    st = S.load_sample(PKG, gsm)
    rma_max = max(rma_max, st.meta['rma_check_max_abs']); bg_max = max(bg_max, st.meta['bg_check_max_rel'])
    res = CC.score_cel(st, pmap, context, pi, gsm)
    panels_equal &= all(res.run.panels[a].gene.tolist() == locked.panels[a].gene.tolist() for a in ('mvp', 'target_only'))
    gamma_equal &= res.run.gamma == locked.gamma
    rows.append(CC.consistency(res, locked, ctx.Xt[row_of[gsm]], CC.panel_genes(locked)))
checks = pd.DataFrame(rows)
checks.to_csv(PKG / 'checks.csv', index=False)
y = locked.scores.set_index(locked.scores.sample_id.astype(str)).loc[checks.sample_id, 'y_true'].to_numpy()
auroc_cel = {'mvp': roc_auc_score(y, checks.p_mvp_cel), 'target_only': roc_auc_score(y, checks.p_to_cel)}
auroc_locked = {arm: float(locked.per_run.loc[locked.per_run.arm == arm, 'auroc'].iloc[0]) for arm in ('mvp', 'target_only')}
ev = K.evaluate(checks, auroc_cel, auroc_locked, panels_equal=bool(panels_equal), gamma_equal=bool(gamma_equal))
complete = len(checks) == 57
summary = {'key': list(K.KEY), 'commit': commit_hash, 'n': len(checks), 'complete': complete, 'f': check_f['passed'],
           'g': ev['g'] and complete, 'h': ev['h'] and complete, 'check_f': check_f, 'eval': ev, 'auroc_cel': auroc_cel,
           'auroc_locked': auroc_locked, 'panels_equal': bool(panels_equal), 'gamma_equal': bool(gamma_equal),
           'rma_check_max_abs': rma_max, 'bg_check_max_rel': bg_max, 'n_ref': len(ref_files), 'downloads': files,
           'rma_log': rma_log, 'hours': round((time.time() - T0) / 3600, 2), 'finished_at': time.strftime('%Y-%m-%d %H:%M:%S %Z')}
(PKG / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
pd.DataFrame(manifest).to_csv(PKG / 'raw_manifest.csv', index=False)
pmap.to_csv(PKG / 'probe_map.csv', index=False, lineterminator='\\n')
print(json.dumps({k: summary[k] for k in ('n', 'f', 'g', 'h', 'auroc_cel', 'auroc_locked', 'panels_equal', 'gamma_equal', 'rma_check_max_abs', 'bg_check_max_rel')}, indent=1, default=float))
print(json.dumps(ev, indent=1, default=float))
"""

ZIP = """# pytest trên gói (Task 1–4), rồi nén. Không raise trước khi nén để phần đã chạy được giữ.
os.environ['KLTN_CEL_RESULTS'] = str(PKG)
os.environ['KLTN_DATA_ROOT'] = str(WORK_ROOT)
t = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_app_cel.py', '-q', '-p', 'no:cacheprovider', '-rs'], capture_output=True, text=True)
(PKG / 'pytest.txt').write_text(t.stdout + t.stderr, encoding='utf-8')
print(t.stdout[-3000:])
archive = Path('/kaggle/working') / f'cel_gse37745_split0_subset0_nt5_{commit_hash[:7]}'
shutil.make_archive(str(archive), 'zip', root_dir=PKG)
print('ARCHIVE', archive.with_suffix('.zip'), f"{archive.with_suffix('.zip').stat().st_size / 1e6:.1f} MB")
assert t.returncode == 0, 'pytest không đạt trên gói'
"""


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell("markdown", MD0), cell("code", CONFIG), cell("code", CLONE), cell("code", R_SETUP), cell("code", DOWNLOAD),
                cell("code", CHECK_F), cell("code", CONTEXT), cell("code", RMA), cell("code", SCORE), cell("code", ZIP)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
