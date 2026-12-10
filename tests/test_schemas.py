import pytest
from pydantic import ValidationError

from app.domain.schemas import LOW_CONFIDENCE_PCT, OUT_OF_SCOPE_PREFIX, EstimationResult


def result_data(estimation_result: EstimationResult, **changes) -> dict:
    return {**estimation_result.model_dump(), **changes}


def test_valid_result_is_accepted(estimation_result):
    assert estimation_result.total_duration_weeks == 14
    assert len(estimation_result.phases) == 3


def test_totals_are_recomputed_from_the_phases(estimation_result):
    """Política FIX: si el modelo suma mal, se corrige en código, sin reintento."""
    result = EstimationResult.model_validate(
        result_data(estimation_result, total_duration_weeks=20, total_cost_eur=99000)
    )

    assert result.total_duration_weeks == sum(p.duration_weeks for p in result.phases)
    assert result.total_cost_eur == sum(p.cost_eur for p in result.phases)


def test_correct_totals_are_kept(estimation_result):
    result = EstimationResult.model_validate(result_data(estimation_result))

    assert result.total_cost_eur == estimation_result.total_cost_eur


def test_confidence_must_be_a_percentage(estimation_result):
    with pytest.raises(ValidationError):
        EstimationResult.model_validate(
            result_data(estimation_result, confidence_pct=120)
        )


def test_at_least_one_phase_is_required(estimation_result):
    with pytest.raises(ValidationError):
        EstimationResult.model_validate(
            result_data(
                estimation_result,
                phases=[],
                total_duration_weeks=1,
                total_cost_eur=0,
            )
        )


def test_json_schema_lists_phases_before_totals():
    schema = EstimationResult.model_json_schema()
    fields = list(schema["properties"])

    assert fields.index("phases") < fields.index("total_duration_weeks")
    assert fields.index("phases") < fields.index("total_cost_eur")
    assert set(schema["required"]) >= {"summary", "phases", "total_cost_eur"}
    assert schema["properties"]["total_cost_eur"]["minimum"] == 0


def test_low_confidence_without_out_of_scope_prefix_is_rejected(estimation_result):
    with pytest.raises(ValidationError, match=OUT_OF_SCOPE_PREFIX):
        EstimationResult.model_validate(
            result_data(estimation_result, confidence_pct=LOW_CONFIDENCE_PCT - 1)
        )


def test_low_confidence_with_out_of_scope_prefix_is_accepted(estimation_result):
    result = EstimationResult.model_validate(
        result_data(
            estimation_result,
            confidence_pct=LOW_CONFIDENCE_PCT - 1,
            summary=f"{OUT_OF_SCOPE_PREFIX} faltan requisitos.",
        )
    )

    assert result.is_out_of_scope
