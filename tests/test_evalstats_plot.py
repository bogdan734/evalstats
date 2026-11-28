import pytest

from evalstats.plot import curves, figure


def test_curves_match_the_readme_table():
    # 300 items with 10% disagreement resolve about 5.1 points
    assert curves([300])[0.10][0] == pytest.approx(5.1, abs=0.05)


def test_more_items_resolve_smaller_differences():
    points = curves([100, 1000, 10000])[0.05]
    assert points[0] > points[1] > points[2]


def test_figure_writes_a_png(tmp_path):
    out = tmp_path / "chart.png"
    figure([100, 1000, 10000], out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
