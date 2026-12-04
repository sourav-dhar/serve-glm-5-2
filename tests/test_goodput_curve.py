"""analysis.goodput_curve renders from a harness summary and refuses without one.

The input is the synthetic cookbook fixture (`docs/cookbook/fixtures/01-summary.json`), so the
figure under test is not a measurement of any engine.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from analysis import goodput_curve  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "docs" / "cookbook" / "fixtures" / "01-summary.json"
SLO = REPO / "loadtest" / "slo.yaml"


def test_render_writes_a_png(tmp_path: Path) -> None:
    out = goodput_curve.render(SUMMARY, tmp_path / "sub" / "curve.png", SLO)
    assert out.exists()
    assert out.read_bytes().startswith(b"\x89PNG")


def test_main_writes_the_figure_and_prints_its_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "curve.png"
    rc = goodput_curve.main(["--report", str(SUMMARY), "--slo", str(SLO), "--out", str(target)])
    assert rc == 0
    assert target.exists()
    assert f"wrote {target}" in capsys.readouterr().out


def test_main_refuses_without_a_report(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no report at"):
        goodput_curve.main(["--report", str(tmp_path / "missing.json")])


def test_render_refuses_an_empty_report(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text('{"levels": []}')
    with pytest.raises(SystemExit, match="no levels"):
        goodput_curve.render(empty, tmp_path / "x.png", SLO)
