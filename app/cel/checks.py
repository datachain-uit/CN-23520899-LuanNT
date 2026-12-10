"""Kiểm chấp nhận của Chức năng 4 (QĐ344, Review 09/12 Bảng 3). Ngưỡng commit trước khi chạy (g), (h); không sửa sau khi thấy kết quả.

(f) bảng probe áp lên series matrix so với tệp biểu hiện của bản dựng: max |Δ| ≤ TOL_F.
(g) vector gen từ CEL so với giá trị huấn luyện: r Pearson ≥ R_MIN với mọi bệnh nhân Te_T.
(h) |Δp| ≤ DP_MAX và cùng nhãn ở 0,5 với mọi bệnh nhân, cả hai nhánh; |ΔAUROC| ≤ DAUC_MAX; panel và γ trùng bản khoá.
TOL_RMA: RMA từng bước so với affy::rma (tuyệt đối) và PM hiệu chỉnh nền tính lại so với thư viện (tương đối).
"""

from __future__ import annotations

import pandas as pd

KEY = ("gse37745", 0, 0, "5", 5)      # cohort, lần chia, tập con, n_T, k của khoá demo
TOL_F = 1e-6
R_MIN = 0.98
DP_MAX = 0.05
DAUC_MAX = 0.01
TOL_RMA = 1e-6
THRESHOLD = 0.5                       # p ≥ 0,5 → LUSC
ARMS = (("mvp", "p_mvp"), ("target_only", "p_to"))


def evaluate(checks: pd.DataFrame, auroc_cel: dict, auroc_locked: dict, panels_equal: bool, gamma_equal: bool) -> dict:
    """Kết luận (g), (h) từ checks.csv (một dòng mỗi bệnh nhân Te_T) và AUROC hai nhánh trên Te_T."""
    dp = pd.concat([(checks[f"{c}_cel"] - checks[f"{c}_locked"]).abs() for _, c in ARMS], axis=1).max(axis=1)
    flip = pd.Series(False, index=checks.index)
    for _, c in ARMS:
        flip |= (checks[f"{c}_cel"] >= THRESHOLD) != (checks[f"{c}_locked"] >= THRESHOLD)
    dauc = {arm: abs(float(auroc_cel[arm]) - float(auroc_locked[arm])) for arm, _ in ARMS}
    r_min = float(checks.r_all.min())
    g = bool(r_min >= R_MIN)
    h = bool((dp <= DP_MAX).all() and not flip.any() and all(v <= DAUC_MAX for v in dauc.values()) and panels_equal and gamma_equal)
    return {"g": g, "h": h, "n": int(len(checks)), "r_min": r_min, "dp_max": float(dp.max()),
            "label_mismatch": checks.sample_id[flip].astype(str).tolist(), "dauc": dauc}
