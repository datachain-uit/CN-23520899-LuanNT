"""Công đoạn 6 của Chức năng 4: bảng probe đại diện của GSE37745 và kiểm (f) (QĐ344, Review 09/12 Bảng 3).

parse_series_matrix, load_platform_annotation_file, collapse_probes chép nguyên văn từ survey_v2/b7_egfr.py của kho neutral
(tag survey-v3.5, commit 455784a), tức các hàm của notebook GEO đã dựng tệp biểu hiện của bốn cohort GEO. Không chọn lại
probe trên tập mẫu khác: bảng probe lấy đúng probe mà collapse_probes giữ trên series matrix.
"""

from __future__ import annotations

import gzip
import io

import numpy as np
import pandas as pd


def parse_series_matrix(path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Như notebook GEO (expression probe × mẫu, metadata Sample_*), thêm GSM → danh sách ô characteristics_ch1 (Y98)."""
    sample_rows, values, in_table = {}, [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                values.append(line)
            elif line.startswith("!Sample_"):
                key, *row = line.split("\t")
                sample_rows.setdefault(key[1:], []).append([x.strip().strip('"') for x in row])
    flat = {}
    for key, rows in sample_rows.items():
        for occurrence, row in enumerate(rows, start=1):
            flat[key if len(rows) == 1 else f"{key}_{occurrence}"] = row
    metadata = pd.DataFrame(flat).set_index("Sample_geo_accession")
    metadata.index.name = "sample_id"
    gsm = list(metadata.index)
    char_lines = sample_rows.get("Sample_characteristics_ch1", [])
    cells = {g: [line[i] for line in char_lines] for i, g in enumerate(gsm)}
    expression = pd.read_csv(io.StringIO("\n".join(values)), sep="\t", index_col=0, low_memory=False)
    expression = expression.loc[:, expression.columns.intersection(metadata.index)]
    return expression.apply(pd.to_numeric, errors="coerce"), metadata, cells


def load_platform_annotation_file(path) -> pd.Series:
    """Như load_platform_annotation của notebook GEO, đọc từ tệp .annot.gz đã tải."""
    rows, in_table = [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_table:
                rows.append(line)
    annotation = pd.read_csv(io.StringIO("".join(rows)), sep="\t", dtype=str)
    id_column = next((c for c in ("ID", "ID_REF", "Probe Set ID") if c in annotation), None)
    gene_column = next((c for c in ("Gene Symbol", "Gene symbol", "GENE_SYMBOL", "Symbol", "gene_assignment") if c in annotation), None)
    if id_column is None or gene_column is None:
        raise ValueError(f"{path}: không nhận diện được cột probe/gene; cột có: {list(annotation.columns)}")
    symbols = annotation.set_index(id_column)[gene_column].fillna("").str.split(" /// ").str[0].str.strip()
    out = symbols[(symbols != "") & ~symbols.str.contains("///", regex=False)]
    out.attrs["gene_column"] = gene_column
    return out


def collapse_probes(expression: pd.DataFrame, symbols: pd.Series) -> pd.DataFrame:
    """Chép đúng notebook GEO: bỏ probe thiếu giá trị, giữ probe phương sai lớn nhất mỗi gen; trả về mẫu × gen (float32)."""
    symbols = symbols.reindex(expression.index).dropna()
    kept = expression.loc[symbols.index].dropna(axis=0, how="any")
    symbols = symbols.loc[kept.index]
    order = kept.var(axis=1).sort_values(ascending=False).index
    kept, symbols = kept.loc[order], symbols.loc[order]
    kept = kept.loc[~symbols.duplicated()]
    kept.index = pd.Index(symbols.loc[kept.index], name="gene")
    return kept.sort_index().T.astype(np.float32)


def build_probe_map(expression: pd.DataFrame, symbols: pd.Series) -> pd.DataFrame:
    """(probeset, gene) của đúng các probe mà collapse_probes giữ (cùng thứ tự sắp phương sai, cùng cách bỏ trùng)."""
    symbols = symbols.reindex(expression.index).dropna()
    kept = expression.loc[symbols.index].dropna(axis=0, how="any")
    symbols = symbols.loc[kept.index]
    order = kept.var(axis=1).sort_values(ascending=False).index
    kept, symbols = kept.loc[order], symbols.loc[order]
    keep = ~symbols.duplicated()
    out = pd.DataFrame({"probeset": symbols.index[keep].astype(str), "gene": symbols[keep].astype(str).to_numpy()})
    return out.sort_values("gene").reset_index(drop=True)


def apply_probe_map(probeset_values: pd.Series, probe_map: pd.DataFrame, genes: np.ndarray) -> np.ndarray:
    """Vector mức gen theo thứ tự genes từ giá trị probeset; gen không có trong bảng probe → ValueError nêu tên gen."""
    by_gene = probe_map.set_index("gene").probeset
    missing = [g for g in genes if g not in by_gene.index]
    if missing:
        raise ValueError(f"{len(missing)} gen không có probeset trong bảng probe: {', '.join(map(str, missing[:20]))}")
    probes = by_gene.loc[list(genes)].to_numpy()
    absent = [p for p in probes if p not in probeset_values.index]
    if absent:
        raise ValueError(f"{len(absent)} probeset không có giá trị: {', '.join(map(str, absent[:20]))}")
    return probeset_values.loc[probes].to_numpy(dtype=float)


def check_f(probe_map: pd.DataFrame, expression: pd.DataFrame, ds, tol: float = 1e-6) -> dict:
    """(f): áp bảng probe lên series matrix (probe × mẫu) cho mọi mẫu và mọi gen của ds, so với ds.X (tệp biểu hiện của bản dựng).

    Bản dựng lưu float32, nên vector của bảng probe được làm tròn về float32 trước khi so.
    """
    worst = 0.0
    for i, sample in enumerate(ds.sample_ids):
        v = apply_probe_map(expression[str(sample)], probe_map, ds.genes).astype(np.float32).astype(float)
        worst = max(worst, float(np.nanmax(np.abs(v - ds.X[i]))))
    return {"max_abs": worst, "n_samples": int(len(ds.sample_ids)), "n_genes": int(len(ds.genes)), "passed": bool(worst <= tol)}


HISTOLOGY = ("histology: adeno", "histology: squamous")     # label_mapping.json của GSE37745 (so khớp nguyên chuỗi)


def luad_lusc_samples(metadata: pd.DataFrame) -> list[str]:
    """172 mẫu LUAD/LUSC của series matrix (trước QC): tập mẫu mà bản dựng GEO dùng để chọn probe phương sai lớn nhất.

    Đọc ô characteristics có giá trị "histology: …" của từng mẫu, so khớp nguyên chuỗi với HISTOLOGY.
    """
    cols = [c for c in metadata.columns if c.startswith("Sample_characteristics_ch1")]
    keep = []
    for sample, row in metadata[cols].iterrows():
        hist = [v for v in row.astype(str) if v.startswith("histology:")]
        if len(hist) == 1 and hist[0] in HISTOLOGY:
            keep.append(str(sample))
    return keep
