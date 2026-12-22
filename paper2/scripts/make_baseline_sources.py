"""Sinh working/baseline_sources.csv: nguồn của từng nhánh so sánh.

    python paper2/scripts/make_baseline_sources.py [--zips <thư mục zip>]
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

from packages import DEFAULT_ZIPS, open_package, rows

OUT = Path(__file__).resolve().parents[1] / "working" / "baseline_sources.csv"
COHORTS = ("gse10245", "gse30219", "gse37745", "gse42127")
S = "results/survey_v2/"
MVP = "rq2_mvp_1b7c021"
W6 = "w6_mvp_20_089965f"
SH = "rq4_h4b_noihc_d74b8c0"
SD = "qd182_d3_shuffled_c36c8c7"
RR = "rq2_r_all_7f097da"


def mvp_row(rule):
    return lambda r: r["method"] == "mvp" and r["gamma_rule"] == rule


def fixed0(space):
    return lambda r: (r["method"] == "mvp" and r["gamma_rule"] == "fixed"
                      and float(r["gamma"]) == 0 and r["prefilter_space"] == space)


def method(name):
    return lambda r: r["method"] == name


# (nhánh, vai trò, gói, thư mục, tên tệp, bộ lọc dòng)
ARMS = [
    ("MVP (main, m5_pos)", "proposed", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", mvp_row("m5_pos")),
    ("MVP allowing gamma = 0 (m5_cv)", "ablation", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", mvp_row("m5_cv")),
    ("Target-only", "baseline (H2, H4a)", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", fixed0("target")),
    ("Target-only, source gene space", "mechanism", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", fixed0("source")),
    ("Select-on-source", "baseline (H2c)", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", method("select_on_source")),
    ("Pooled", "baseline (H2c)", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", method("pooled")),
    ("IHC-2", "knowledge panel (H2b)", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", method("ihc_2")),
    ("IHC-4", "knowledge panel (H2b)", MVP, S + "RQ2_mvp", "rq2_mvp_per_run.csv", method("ihc_4")),
    ("ptLasso", "descriptive baseline", RR, "rq2_r/results_survey_v2/RQ2_r", "rq2_r_per_run.csv", method("ptlasso")),
    ("Trans-GLM", "descriptive baseline", RR, "rq2_r/results_survey_v2/RQ2_r", "rq2_r_per_run.csv", method("transglm")),
    ("MVP, permuted source labels", "negative control (H4b)", SH, S + "RQ2_mvp_shuffled", "rq2_mvp_per_run.csv", mvp_row("m5_pos")),
    ("MVP allowing gamma = 0, permuted", "negative control", SH, S + "RQ2_mvp_shuffled", "rq2_mvp_per_run.csv", mvp_row("m5_cv")),
    ("Select-on-source, permuted", "negative control", SD, S + "RQ2_d3_shuffled", "rq2_mvp_per_run.csv", method("select_on_source")),
    ("Pooled, permuted", "negative control", SD, S + "RQ2_d3_shuffled", "rq2_mvp_per_run.csv", method("pooled")),
    ("MVP without IHC genes", "ablation", SH, S + "RQ2_mvp_noIHC", "rq2_mvp_per_run.csv", mvp_row("m5_pos")),
    ("Target-only without IHC genes", "ablation", SH, S + "RQ2_mvp_noIHC", "rq2_mvp_per_run.csv", fixed0("target")),
    ("MVP, 20 splits", "sensitivity", W6, S + "RQ2_mvp_20", "rq2_mvp_per_run.csv", mvp_row("m5_pos")),
    ("Target-only, 20 splits", "sensitivity", W6, S + "RQ2_mvp_20", "rq2_mvp_per_run.csv", fixed0("target")),
    ("Select-on-source, 20 splits", "sensitivity", W6, S + "RQ2_mvp_20", "rq2_mvp_per_run.csv", method("select_on_source")),
    ("Pooled, 20 splits", "sensitivity", W6, S + "RQ2_mvp_20", "rq2_mvp_per_run.csv", method("pooled")),
]


def in_history(commit):
    return subprocess.run(["git", "merge-base", "--is-ancestor", commit, "kltn-final"], capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", default=DEFAULT_ZIPS)
    zips = ap.parse_args().zips
    packages, cache, out = {}, {}, []
    for arm, role, pkg, folder, name, keep in ARMS:
        if pkg not in packages:
            packages[pkg] = open_package(pkg, zips)
        zf, sha = packages[pkg]
        n, levels, budgets, commits, dates = 0, set(), set(), set(), set()
        for c in COHORTS:
            key = (pkg, folder, c)
            if key not in cache:
                cache[key] = (rows(zf, f"{folder}/{c}/{name}"), json.loads(zf.read(f"{folder}/{c}/config.json")))
            data, cfg = cache[key]
            mine = [r for r in data if keep(r)]
            if not mine:
                raise SystemExit(f"{arm}: không có dòng nào ở {c}")
            if not cfg["traceable"]:
                raise SystemExit(f"{arm}: {c} không truy vết được")
            n += len(mine)
            levels |= {r["n_t"] for r in mine}
            budgets |= {int(r["k"]) for r in mine}
            commits.add(cfg["commit_hash"])
            dates.add(cfg["generated_at"][:10])
        (commit,) = commits
        out.append({
            "arm": arm, "role": role, "package": f"{pkg}_results.zip", "package_sha256": sha,
            "member": f"{folder}/<cohort>/{name}", "commit": commit[:7], "commit_in_kltn_final": in_history(commit),
            "run_date_utc": " ".join(sorted(dates)), "traceable": True, "n_rows": n,
            "n_T": " ".join(sorted(levels, key=lambda x: (x == "pool", int(x) if x.isdigit() else 0))),
            "k": " ".join(map(str, sorted(budgets))),
        })
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['arm']:<36}{r['commit']}  kltn-final={r['commit_in_kltn_final']}  rows={r['n_rows']:<6} n_T={r['n_T']}  k={r['k']}")


if __name__ == "__main__":
    main()
