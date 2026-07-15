import copy
import json
from pathlib import Path

import pytest

import scoring.openaire_native as native
from scoring.openaire_native import (
    EXPECTED_FROZEN_IDS,
    NATIVE_ADAPTER_SHA256,
    NATIVE_CONTRACT_SHA256,
    OpenAIRENativeContractError,
    OpenAIRENativeRecordError,
    adapt_openaire_native_record,
    load_native_contract,
    native_query_parameters,
    normalize_evaluation_time,
    recognized_license_query_values,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "openaire_native_cases.json"
CASES = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
EVALUATION_TIME = CASES["evaluation_time"]


def _states(envelope):
    return {
        signal["id"]: signal["state"]
        for signal in envelope["result"]["signals"]
    }


def test_contract_and_query_parameters_are_pinned():
    contract = load_native_contract()
    assert contract["frozen_eligibility"]["expected_unique_ids"] == EXPECTED_FROZEN_IDS
    assert contract["cost_guard"]["hard_run_cost_cap_usd"] == 2.0
    assert len(NATIVE_CONTRACT_SHA256) == 64
    assert len(NATIVE_ADAPTER_SHA256) == 64
    parameters = native_query_parameters()
    assert parameters["coar_access_codes"] == [
        "c_14cb",
        "c_16ec",
        "c_abf2",
        "c_f1cf",
    ]
    assert parameters["controlled_subject_schemes"] == ["FOS", "SDG"]
    assert parameters["person_pid_schemes"] == ["orcid"]


def test_evaluation_time_normalization_is_canonical_utc():
    assert normalize_evaluation_time("2026-07-15T08:00:00-04:00") == (
        "2026-07-15T12:00:00Z"
    )


def test_positive_native_record_scores_only_seven_pilot_signals():
    envelope = adapt_openaire_native_record(
        CASES["positive"], evaluation_time=EVALUATION_TIME
    )
    states = _states(envelope)
    assert {signal for signal, state in states.items() if state == "present"} == {
        "S4",
        "H2",
        "H5",
        "A1",
        "A2",
        "A3",
        "A4",
    }
    assert sum(state == "unsupported" for state in states.values()) == 18
    assert envelope["result"]["scoring"]["share_score"] == 28
    assert envelope["source"]["frozen_source_id"] == CASES["positive"][
        "frozen_source_id"
    ]
    assert envelope["source"]["frozen_source_id"] == envelope["source"]["native_id"]


def test_explicit_negative_evidence_does_not_become_not_evaluable():
    envelope = adapt_openaire_native_record(
        CASES["negative"], evaluation_time=EVALUATION_TIME
    )
    states = _states(envelope)
    assert states["S4"] == "absent"
    assert states["H2"] == "absent"
    assert states["H5"] == "absent"
    assert states["A1"] == "present"
    assert states["A2"] == "present"
    assert states["A3"] == "absent"
    assert states["A4"] == "absent"
    assert envelope["result"]["scoring"]["share_score"] == 8


def test_unknown_namespaces_and_governance_values_remain_not_evaluable():
    envelope = adapt_openaire_native_record(
        CASES["unknown"], evaluation_time=EVALUATION_TIME
    )
    states = _states(envelope)
    for signal_id in ("S4", "H2", "A1", "A2", "A3", "A4"):
        assert states[signal_id] == "not_evaluable"
    assert states["H5"] == "source_missing"
    assert envelope["result"]["scoring"]["share_score"] == 0


def test_namespace_does_not_infer_open_access():
    record = copy.deepcopy(CASES["positive"])
    record["bestAccessRight"] = None
    record["instances"] = [{"pids": [{"scheme": "pdb", "value": "1ABC"}]}]
    envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
    states = _states(envelope)
    assert states["A1"] == "source_missing"
    assert states["A4"] == "source_missing"


@pytest.mark.parametrize(
    ("embargo_end", "expected_state"),
    [("2026-07-16", "absent"), ("2026-07-15", "present"), (None, "absent")],
)
def test_embargo_uses_only_end_date_and_pinned_evaluation_time(
    embargo_end, expected_state
):
    record = copy.deepcopy(CASES["positive"])
    record["bestAccessRight"] = {
        "code": "c_f1cf",
        "label": "EMBARGO",
        "scheme": (
            "http://vocabularies.coar-repositories.org/documentation/"
            "access_rights/"
        ),
    }
    record["instances"] = []
    record["embargoEndDate"] = embargo_end
    envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
    assert _states(envelope)["A4"] == expected_state


def test_future_embargo_conflicting_with_open_access_is_not_evaluable():
    record = copy.deepcopy(CASES["positive"])
    record["embargoEndDate"] = "2027-01-01"
    envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
    assert _states(envelope)["A4"] == "not_evaluable"


def test_publication_and_collection_dates_are_rejected_as_unknown_input_fields():
    for field in ("publicationDate", "dateOfCollection"):
        record = copy.deepcopy(CASES["positive"])
        record[field] = "2020-01-01"
        with pytest.raises(OpenAIRENativeRecordError, match="unknown field"):
            adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)


def test_free_text_keyword_is_not_controlled_subject_evidence():
    record = copy.deepcopy(CASES["positive"])
    record["subjects"] = [
        {"subject": {"scheme": "keyword", "value": "FOS: natural sciences"}}
    ]
    envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
    assert _states(envelope)["S4"] == "absent"


def test_orcid_pending_and_invalid_orcid_do_not_pass():
    for scheme, value in (
        ("orcid_pending", "0000-0002-1825-0097"),
        ("orcid", "0000-0002-1825-0098"),
    ):
        record = copy.deepcopy(CASES["positive"])
        record["authors"][0]["pid"]["id"] = {"scheme": scheme, "value": value}
        envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
        assert _states(envelope)["H2"] == "not_evaluable"


def test_malformed_signal_arrays_fail_closed_without_corrupting_other_signals():
    record = copy.deepcopy(CASES["positive"])
    record["subjects"] = {"subject": {"scheme": "FOS", "value": "01"}}
    envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
    states = _states(envelope)
    assert states["S4"] == "failed"
    assert states["H5"] == "present"
    assert states["A1"] == "present"


def test_exact_join_identity_and_ascii_are_mandatory():
    mismatch = copy.deepcopy(CASES["positive"])
    mismatch["native_id"] += "-different"
    with pytest.raises(OpenAIRENativeRecordError, match="exact string equality"):
        adapt_openaire_native_record(mismatch, evaluation_time=EVALUATION_TIME)

    non_ascii = copy.deepcopy(CASES["positive"])
    non_ascii["native_id"] = non_ascii["frozen_source_id"] = "doi::café"
    with pytest.raises(OpenAIRENativeRecordError, match="ASCII"):
        adapt_openaire_native_record(non_ascii, evaluation_time=EVALUATION_TIME)


@pytest.mark.parametrize(
    "evaluation_time",
    ["2026-07-15T12:00:00", "not-a-time", ""],
)
def test_evaluation_time_must_be_explicit_and_timezone_aware(evaluation_time):
    with pytest.raises(OpenAIRENativeRecordError, match="evaluation_time"):
        adapt_openaire_native_record(
            CASES["positive"], evaluation_time=evaluation_time
        )


def test_serialized_bigquery_json_is_accepted_but_malformed_json_is_rejected():
    record = copy.deepcopy(CASES["positive"])
    for field in ("bestAccessRight", "descriptions", "instances", "subjects", "authors"):
        record[field] = json.dumps(record[field], sort_keys=True)
    envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
    assert envelope["result"]["scoring"]["share_score"] == 28

    record["subjects"] = "{broken"
    with pytest.raises(OpenAIRENativeRecordError, match="malformed serialized JSON"):
        adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)


def test_output_is_deterministic_and_does_not_emit_raw_descriptions():
    first = adapt_openaire_native_record(
        CASES["positive"], evaluation_time=EVALUATION_TIME
    )
    second = adapt_openaire_native_record(
        copy.deepcopy(CASES["positive"]), evaluation_time=EVALUATION_TIME
    )
    assert first == second
    output = json.dumps(first, sort_keys=True)
    assert CASES["positive"]["descriptions"][0] not in output
    h5 = next(signal for signal in first["result"]["signals"] if signal["id"] == "H5")
    assert len(h5["evidence"][0]["sha256"]) == 64


def test_mixed_or_unknown_license_set_does_not_overstate_permissiveness():
    record = copy.deepcopy(CASES["positive"])
    record["instances"] = [
        {"license": "CC 0"},
        {"license": "rightsstatements.org/InC/1.0"},
    ]
    envelope = adapt_openaire_native_record(record, evaluation_time=EVALUATION_TIME)
    states = _states(envelope)
    assert states["A2"] == "present"
    assert states["A3"] == "not_evaluable"


def test_coverage_license_vocabulary_includes_exact_0_4_registry_values():
    values = recognized_license_query_values()
    assert "cc 0" in values
    assert "http://spdx.org/licenses/etalab-2.0.html#licensetext" in values
    assert "pdm" not in values


def test_contract_loader_fails_if_pinned_bytes_move(monkeypatch, tmp_path):
    moved = tmp_path / "moved.json"
    moved.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(native, "NATIVE_CONTRACT_PATH", moved)
    load_native_contract.cache_clear()
    try:
        with pytest.raises(OpenAIRENativeContractError, match="bytes moved"):
            load_native_contract()
    finally:
        load_native_contract.cache_clear()
