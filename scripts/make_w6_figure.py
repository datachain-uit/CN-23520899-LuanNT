"""Hình W6 (Review 04/12 Mục 5.3, "Hình W6"; QĐ335): phân bố Δ_s theo 20 lần chia cho MVP so với target-only (C1), select-on-source (C2)
và pooled (C3), theo cohort và n_T.

Chỉ vẽ lại số đã có: mỗi điểm là một giá trị Δ_s của w6_split_values.csv; dấu gạch là trung bình (mean_delta của w6_cells.csv); nhãn
của ô lấy nguyên từ w6_cells.csv. Không tính lại thống kê. Cùng quy tắc chữ của QĐ232 (make_rq2_rq4_figures.py): đúng bề rộng in,
không chữ nào dưới 7 pt; profile thesis (tiếng Việt, 152 mm, Times New Roman) hoặc paper (tiếng Anh, 190 mm).

    python scripts/make_w6_figure.py --input <W6_tables/ hoặc w6_tables_<commit>_results.zip> [--profile thesis] [--out W6_figures]

Đầu ra: <out>/fig_w6_split_deltas.pdf, figures_manifest.csv, config.json.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import make_rq2_rq4_figures as F  # noqa: E402
from survey_v2.data import sha256  # noqa: E402
from survey_v2.runlog import all_versions, results_dir, start_run, write_config  # noqa: E402

COHORTS = ("gse10245", "gse30219", "gse37745", "gse42127")
N_T = ("5", "10", "20")
COMPARISONS = ("C1", "C2", "C3")
MARGIN = 0.01
NAME = "fig_w6_split_deltas.pdf"
TEXT = {
    "paper": {"panel": {"C1": "C1: MVP − target-only (H2)", "C2": "C2: MVP − select-on-source (H2c)", "C3": "C3: MVP − pooled (H2c)"},
              "y": "Δ AUROC per split", "lower": "MVP lower", "mean": "mean over 20 splits", "split": "one split", "margin": "±0.01",
              "caption": "Split-level Δ_s (mean over 4 nested subsets and k ∈ {2, 3, 5}) for 20 splits per cell; bars are means; dashed lines "
                         "mark ±0.01; cells labelled 'MVP lower' (two-sided Wilcoxon, Holm over 11 cells, |mean| > 0.01) are highlighted. "
                         "Test sets of two splits share about one third of patients, so the 20 values are not independent."},
    "thesis": {"panel": {"C1": "C1: MVP − target-only (H2)", "C2": "C2: MVP − select-on-source (H2c)", "C3": "C3: MVP − pooled (H2c)"},
               "y": "Δ AUROC mỗi lần chia", "lower": "MVP thấp hơn", "mean": "trung bình 20 lần chia", "split": "một lần chia", "margin": "±0,01",
               "caption": "Δ_s của từng lần chia (trung bình qua 4 tập con và k ∈ {2, 3, 5}), 20 lần chia mỗi ô; vạch ngang là trung bình; "
                          "đường đứt đoạn là ±0,01; ô có nhãn MVP thấp hơn (Wilcoxon hai phía, Holm qua 11 ô, |trung bình| > 0,01) được tô "
                          "đậm. Tập kiểm tra của hai lần chia trùng khoảng một phần ba bệnh nhân nên 20 giá trị không độc lập."},
}
HEIGHT_MM = {"paper": 150, "thesis": 135}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="thư mục W6_tables/ hoặc zip chứa results/survey_v2/W6_tables/")
    ap.add_argument("--profile", choices=sorted(TEXT), default="thesis")
    ap.add_argument("--out", default="W6_figures")
    return ap.parse_args(argv)


def read_w6(src: Path) -> dict:
    names = {"split": "w6_split_values.csv", "cells": "w6_cells.csv"}
    out, raw = {}, {}
    if Path(src).suffix == ".zip":
        with zipfile.ZipFile(src) as zf:
            for key, name in names.items():
                hit = [n for n in zf.namelist() if n.endswith(f"W6_tables/{name}")]
                if len(hit) != 1:
                    raise SystemExit(f"{src}: cần đúng một W6_tables/{name}, có {len(hit)}")
                raw[key] = zf.read(hit[0])
    else:
        for key, name in names.items():
            raw[key] = (Path(src) / name).read_bytes()
    for key, data in raw.items():
        out[key] = pd.read_csv(io.BytesIO(data), dtype={"n_t": str}, encoding="utf-8-sig")
    return out


def positions():
    """Vị trí x của từng ô (cohort, n_T) theo thứ tự cohort rồi n_T; có khoảng trống giữa các cohort. GSE10245 không có n_T = 20."""
    pos, x = {}, 0.0
    for c in COHORTS:
        for n in N_T:
            if c == "gse10245" and n == "20":
                continue
            pos[(c, n)] = x
            x += 1.0
        x += 0.8
    return pos


def figure(t: dict, profile: str):
    plt, T, FT = F._plt(profile), TEXT[profile], F.TEXT[profile]
    w = F.WIDTH_MM[profile]["full"]
    fig, axes = plt.subplots(len(COMPARISONS), 1, figsize=(w * F.MM, HEIGHT_MM[profile] * F.MM), sharex=True, layout="constrained")
    split, cells = t["split"], t["cells"].set_index(["comparison", "cohort", "n_t"])
    pos = positions()
    rng = np.random.default_rng(0)                                   # chỉ để rải điểm theo chiều ngang, không ảnh hưởng số
    for ax, comp in zip(axes, COMPARISONS):
        for (c, n), x in pos.items():
            v = split[(split.comparison == comp) & (split.cohort == c) & (split.n_t == n)].delta_s.to_numpy(float)
            if len(v) != 20:
                raise ValueError(f"{comp} {c} n_T={n}: {len(v)} lần chia, cần 20")
            lab = cells.loc[(comp, c, n), "label"]
            low = lab == "MVP lower"
            col = "C3" if low else ("0.45" if c in F.PLATFORM else "C0")
            ax.scatter(x + rng.uniform(-0.22, 0.22, len(v)), v, s=6, color=col, alpha=0.75, lw=0, label=T["split"] if (c, n) == ("gse10245", "5") else None)
            ax.plot([x - 0.32, x + 0.32], [cells.loc[(comp, c, n), "mean_delta"]] * 2, color="black", lw=1.2,
                    label=T["mean"] if (c, n) == ("gse10245", "5") else None)
            if low:
                ax.axvspan(x - 0.45, x + 0.45, color="C3", alpha=0.08, lw=0)
        ax.axhline(0, color="0.5", lw=0.6)
        for m in (-MARGIN, MARGIN):
            ax.axhline(m, color="0.3", lw=0.6, ls="--")
        ax.set_title(T["panel"][comp], loc="left")
        ax.set_ylabel(T["y"])
        F._decimal(ax, FT)
    axes[0].legend(frameon=False, loc="upper right", ncol=2)
    ticks = list(pos.values())
    axes[-1].set_xticks(ticks, [n for (_, n) in pos])
    axes[-1].annotate("$n_T$", xy=(0, 0), xycoords="axes fraction", xytext=(-14, -4), textcoords="offset points", ha="right", va="top",
                      fontsize=F.NT_LABEL_PT)
    for c in COHORTS:                                                  # tên cohort dưới trục, giữa các ô của cohort
        xs = [x for (cc, _), x in pos.items() if cc == c]
        axes[-1].annotate(F.cohort_label(c, FT), xy=(np.mean(xs), 0), xycoords=("data", "axes fraction"), xytext=(0, -16),
                          textcoords="offset points", ha="center", va="top", fontsize=F.FONT_SMALL)
    return fig


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    t = read_w6(args.input)
    out = results_dir(args.out)
    fig = figure(t, args.profile)
    min_pt = F.check_lettering(fig)
    w_in, h_in = fig.get_size_inches()
    p = out / NAME
    fig.savefig(p)
    manifest = pd.DataFrame([{"figure": NAME, "sha256": sha256(p), "sources": "W6_tables/w6_split_values.csv W6_tables/w6_cells.csv",
                              "profile": args.profile, "width_mm": round(w_in / F.MM, 1), "height_mm": round(h_in / F.MM, 1),
                              "min_font_pt": min_pt, "caption": TEXT[args.profile]["caption"]}])
    manifest.to_csv(out / "figures_manifest.csv", index=False, encoding="utf-8-sig")
    cfg = {"experiment": "W6_figures", "profile": args.profile, "input": str(args.input), "input_sha256": sha256(Path(args.input))
           if Path(args.input).is_file() else None, "note": "chỉ vẽ lại số của W6_tables; không tính lại thống kê",
           "elapsed_s": time.time() - t0, "versions": all_versions()}
    write_config(out, prov, cfg)
    print(manifest.drop(columns=["caption"]).to_string(index=False))
    print("ghi", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
