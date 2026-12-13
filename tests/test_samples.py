"""Validate the two previously captured live sample artifacts without raw replay."""

from pathlib import Path

import pytest

from scout.schemas import MarketBrief

ROOT = Path(__file__).resolve().parents[1] / "samples"


def test_required_live_samples_remain_valid_and_attributed():
    for name in ("clear_request", "ambiguous_request"):
        directory = ROOT / name
        if not (directory / "brief.json").exists() or not (directory / "brief.md").exists():
            pytest.skip("Provider-derived local samples are excluded from Git pending distribution permission")
        brief = MarketBrief.model_validate_json((directory / "brief.json").read_text())
        markdown = (directory / "brief.md").read_text()
        # These artifacts predate the current renderer; verify their own content.
        assert brief.summary in markdown
        assert brief.demand.text in markdown
        assert "The Adzuna API" in markdown
        assert brief.stats.demand.assessed == 50
        assert brief.recommended_salary_band is None
        assert any("Live provider request initiated" in note for note in brief.run_notes)
        if name == "ambiguous_request":
            assert any("Clarification question:" in note for note in brief.run_notes)
            assert any("Clarification answer:" in note for note in brief.run_notes)
