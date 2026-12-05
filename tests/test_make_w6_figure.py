"""scripts/make_w6_figure.py (Review 04/12 Mục 5.3, Hình W6): vẽ lại W6_tables, không tính lại; đúng bề rộng in, chữ ≥ 7 pt."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import make_rq2_rq4_figures as F  # noqa: E402
from scripts import make_w6_figure as G  # noqa: E402


def _w6(tmp_path, drop_one=False):
    rows, cells = [], []
    for comp in G.COMPARISONS:
        for (c, n) in G.positions():
            vals = np.linspace(-0.02, 0.03, 20)
            rows += [{"comparison": comp, "cohort": c, "n_t": n, "split": s, "delta_s": v} for s, v in enumerate(vals)]
            cells.append({"comparison": comp, "cohort": c, "n_t": n, "mean_delta": vals.mean(),
                          "label": "MVP lower" if (comp, c) == ("C2", "gse42127") else "inconclusive"})
    split = pd.DataFrame(rows)
    if drop_one:
        split = split.iloc[1:]
    d = tmp_path / "W6_tables"
    d.mkdir()
    split.to_csv(d / "w6_split_values.csv", index=False)
    pd.DataFrame(cells).to_csv(d / "w6_cells.csv", index=False)
    return d


def test_positions_cover_eleven_cells():
    pos = G.positions()
    assert len(pos) == 11 and ("gse10245", "20") not in pos


@pytest.mark.parametrize("profile,width", [("thesis", 155), ("paper", 190)])
def test_figure_width_lettering_and_platform_label(tmp_path, profile, width):
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    fig = G.figure(G.read_w6(_w6(tmp_path)), profile)
    assert round(fig.get_size_inches()[0] / F.MM) == width
    assert F.check_lettering(fig) >= 7
    assert any("GSE42127 (GPL6884" in a.get_text() for a in fig.findobj(Text))
    plt.close(fig)


def test_figure_requires_twenty_splits_per_cell(tmp_path):
    with pytest.raises(ValueError):
        G.figure(G.read_w6(_w6(tmp_path, drop_one=True)), "thesis")
