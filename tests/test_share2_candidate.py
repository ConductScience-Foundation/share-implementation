from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scoring.share2_candidate import (
    DEFAULT_MANIFEST_PATH,
    EXPECTED_REPORTED_UNSCORED,
    CandidateContractError,
    CandidateInputError,
    candidate_signal_ids,
    load_candidate_manifest,
    main,
    score_candidate_signals,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "share2_candidate_cases.json"
EXPECTED_MANIFEST_SHA256 = (
    "18a10ca798eacf502519933a08c68ab35457e301580b855471862816c47f638b"
)


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_vendored_manifest_has_pinned_canonical_bytes_and_contract_metadata():
    payload = DEFAULT_MANIFEST_PATH.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == EXPECTED_MANIFEST_SHA256

    manifest = load_candidate_manifest()
    fixture = _fixture()
    assert manifest["contract"]["version"] == fixture["rubric_version"]
    assert manifest["contract"]["status"] == "validated_candidate"
    assert manifest["contract"]["adopted"] is False
    assert manifest["contract"]["live"] is False
    assert manifest["contract"]["denominator"] == 25
    assert manifest["contract"]["points_per_signal"] == 4
    assert manifest["fingerprints"]["evaluation_signal_id_sha256"] == fixture[
        "evaluation_signal_id_sha256"
    ]
    assert list(candidate_signal_ids(manifest)) == fixture["signal_ids"]


@pytest.mark.parametrize("case", _fixture()["cases"], ids=lambda case: case["name"])
def test_candidate_score_parity_fixture(case):
    signal_ids = _fixture()["signal_ids"]
    decisions = {signal_id: case["default"] for signal_id in signal_ids}
    decisions.update(case["overrides"])

    result = score_candidate_signals(decisions)

    assert result["share_score"] == case["expected_score"]
    assert result["signals_present"] == case["expected_counts"]["present"]
    assert result["signals_absent"] == case["expected_counts"]["absent"]
    assert result["signals_unsupported_or_not_evaluable"] == case[
        "expected_counts"
    ]["unsupported_or_not_evaluable"]
    assert sum(bucket["score"] for bucket in result["per_bucket"].values()) == result[
        "share_score"
    ]


def test_missing_and_explicit_none_share_the_third_state_without_shrinking_denominator():
    result = score_candidate_signals({"S1": True, "R1": None})

    assert result["share_score"] == 4.0
    assert result["denominator"] == 25
    assert result["signals_present"] == 1
    assert result["signals_unsupported_or_not_evaluable"] == 24
    states = {row["id"]: row["state"] for row in result["signal_results"]}
    assert states["R1"] == "unsupported_or_not_evaluable"
    assert states["E5"] == "unsupported_or_not_evaluable"


@pytest.mark.parametrize("outcome", EXPECTED_REPORTED_UNSCORED)
def test_reported_outcomes_are_rejected(outcome):
    with pytest.raises(CandidateInputError, match="reported outcome"):
        score_candidate_signals({outcome: True})


@pytest.mark.parametrize("unknown", ["citation_count", "Rc1", "X1", "s1"])
def test_unknown_fields_and_detector_ids_are_rejected(unknown):
    with pytest.raises(CandidateInputError, match="unknown"):
        score_candidate_signals({unknown: True})


@pytest.mark.parametrize("value", [0, 1, "true", [], {}])
def test_only_real_tri_state_values_are_accepted(value):
    with pytest.raises(CandidateInputError, match="True, False, or None"):
        score_candidate_signals({"S1": value})


def test_result_is_deterministic_json_and_does_not_mutate_input():
    decisions = {"E5": False, "S1": True, "A2": None}
    original = decisions.copy()

    first = score_candidate_signals(decisions)
    second = score_candidate_signals(decisions)

    assert decisions == original
    assert first == second
    assert json.loads(json.dumps(first)) == first
    assert first["rubric_version"] == "2.0.0-beta.1"
    assert first["implementation_version"] == "0.2.0"
    assert first["score_kind"] == "share_2_candidate"
    assert first["adopted"] is False
    assert first["live"] is False


def test_manifest_contract_drift_is_refused(tmp_path):
    manifest = load_candidate_manifest()
    manifest["contract"]["denominator"] = 19
    moved = tmp_path / "moved.json"
    moved.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(CandidateContractError, match="denominator moved"):
        score_candidate_signals({}, manifest_path=moved)


def test_manifest_byte_drift_is_refused_even_when_json_meaning_is_unchanged(tmp_path):
    moved = tmp_path / "reformatted.json"
    moved.write_text(
        json.dumps(load_candidate_manifest(), indent=4),
        encoding="utf-8",
    )

    with pytest.raises(CandidateContractError, match="manifest bytes moved"):
        score_candidate_signals({}, manifest_path=moved)


def test_cli_scores_an_explicit_decision_file(tmp_path, capsys):
    decisions = tmp_path / "decisions.json"
    decisions.write_text(json.dumps({"S1": True, "R1": None}), encoding="utf-8")

    assert main([str(decisions)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["share_score"] == 4.0
    assert output["rubric_status"] == "validated_candidate"


def test_legacy_scorer_remains_importable_with_its_historical_result_shape():
    from scoring.rescore_unified import score_record

    result = score_record(
        {"field": True},
        [("Historical signal", "field", lambda value: value is True, "S")],
    )

    assert result["share_score"] == 4.0
    assert set(result) == {
        "share_score",
        "signals_present",
        "signals_available",
        "per_bucket",
        "signal_results",
    }
