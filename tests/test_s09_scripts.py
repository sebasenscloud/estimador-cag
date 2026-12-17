"""Partes puras de los scripts de la Sesión 9 (sin LLM, OpenAI ni base)."""

import pytest

from scripts.compare_reformulation_s09 import EXPECTED_SECTOR, Hit, score


def hit(distance, sector="ecommerce", budget="B1", module=None):
    return Hit(distance=distance, sector=sector, budget_id=budget, module=module)


def test_score_measures_quality_of_the_ranking():
    hits = [
        hit(0.40, budget="B1", module="Project Management"),
        hit(0.42, budget="B1"),
        hit(0.44, sector="finance", budget="B2"),
        hit(0.46, budget="B3", module="Project Management"),
        hit(0.48, budget="B3"),
        hit(0.60, budget="B4"),
    ]

    result = score(hits, "ecommerce")

    assert result.best == 0.40
    assert result.mean_top5 == pytest.approx(0.44)
    assert result.sector_ok == pytest.approx(5 / 6)
    assert result.pm_noise == pytest.approx(2 / 6)
    assert result.distinct_budgets == 4


def test_score_of_an_empty_ranking_is_the_worst_case():
    result = score([], "finance")
    assert (result.best, result.sector_ok, result.distinct_budgets) == (1.0, 0.0, 0)


def test_every_example_transcript_has_an_expected_sector():
    assert set(EXPECTED_SECTOR.values()) == {"finance", "ecommerce", "healthcare"}


def test_separating_thresholds_need_evidence_for_positives_and_none_for_negatives():
    from scripts.calibrate_threshold_s09 import Probe, separating_thresholds

    def probe(kind, *distances):
        return Probe("q", kind, None, list(distances), [None] * len(distances))

    probes = [
        probe("positiva", 0.30, 0.45),
        probe("positiva", 0.46, 0.50),
        probe("negativa", 0.68, 0.70),
    ]

    assert separating_thresholds(probes, grid=(0.40, 0.50, 0.60, 0.70)) == [0.50, 0.60]
