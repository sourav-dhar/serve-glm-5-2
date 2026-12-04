"""Which SLO a harness report is scored under (shared by the analysis scripts).

A level's per-request goodput bounds are baked into its numbers when the harness writes the report,
so re-reading the report under a different SLO file would mix two sets of targets. The report
therefore records the SLO it was scored under (``meta.slo``), and the analysis uses that one:

- ``--slo`` not passed and the report has ``meta.slo``: the report's own targets.
- ``--slo`` passed and the report has ``meta.slo``: the two must agree on every target, else the
  script stops and names the targets that differ.
- no ``meta.slo`` (an older report): the ``--slo`` file, or ``loadtest/slo.yaml`` by default.

A report from before WP-04 also lacks each level's unrounded ``raw`` values; pass or fail is then
decided on the rounded display numbers, and ``raw_warning`` says so.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.slo import Slo, load_slo  # noqa: E402

DEFAULT_SLO_PATH = "loadtest/slo.yaml"
TARGET_KEYS = ("ttft_p95_ms", "e2e_p99_s", "success_rate", "goodput_fraction")


def _targets(slo: Slo) -> dict[str, float]:
    return {key: float(getattr(slo, key)) for key in TARGET_KEYS}


def _slo_from_meta(meta_slo: Mapping[str, Any]) -> Slo:
    missing = [key for key in TARGET_KEYS if key not in meta_slo]
    if missing:
        raise SystemExit(
            f"the report's meta.slo is missing {', '.join(missing)}; it cannot be scored under it"
        )
    return Slo(
        # The request shape is not scored; an older report may not record it.
        prompt_tokens=int(meta_slo.get("prompt_tokens", 0)),
        output_tokens=int(meta_slo.get("output_tokens", 0)),
        ttft_p95_ms=float(meta_slo["ttft_p95_ms"]),
        e2e_p99_s=float(meta_slo["e2e_p99_s"]),
        success_rate=float(meta_slo["success_rate"]),
        goodput_fraction=float(meta_slo["goodput_fraction"]),
    )


def resolve_slo(data: Mapping[str, Any], slo_path: str | None) -> tuple[Slo, str]:
    """The SLO to score ``data`` (a loaded report) under, and a line saying where it came from.

    Raises ``SystemExit`` when ``slo_path`` was given and its targets differ from the report's.
    """
    meta_slo = (data.get("meta") or {}).get("slo")
    if not meta_slo:
        path = slo_path or DEFAULT_SLO_PATH
        how = "the report records no SLO; " + (
            f"scored under {path}" if slo_path else f"scored under the default {path}"
        )
        return load_slo(path), how
    from_report = _slo_from_meta(meta_slo)
    if slo_path is None:
        return from_report, "the SLO recorded in the report (meta.slo)"
    from_file = load_slo(slo_path)
    have, want = _targets(from_report), _targets(from_file)
    differ = [
        f"{key}: report {have[key]:g}, {slo_path} {want[key]:g}"
        for key in TARGET_KEYS
        if have[key] != want[key]
    ]
    if differ:
        raise SystemExit(
            f"--slo {slo_path} does not match the SLO this report was scored under; "
            "differing targets: " + "; ".join(differ) + ". Drop --slo to use the report's own."
        )
    return from_report, f"{slo_path} (matches the SLO recorded in the report)"


def raw_warning(levels: Sequence[Mapping[str, Any]]) -> str | None:
    """A warning when some levels lack ``raw`` (pre-WP-04 reports), else None."""
    n_missing = sum(1 for lv in levels if not lv.get("raw"))
    if not n_missing:
        return None
    return (
        f"warning: {n_missing} of {len(levels)} levels have no unrounded 'raw' values "
        "(a report from before WP-04); pass or fail uses the rounded display values, so a level "
        "near a target can be misjudged"
    )
