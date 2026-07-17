from __future__ import annotations

import hashlib
import json

import pytest

from scoring.interpretability import (
    MAP_VERSION,
    InterpretabilityContractError,
    RuleDecision,
    RuleMatch,
    accepted_form_ids,
    build_evidence_bundle,
    decide,
    description_is_substantive,
    embargo_is_inactive,
    has_open_data_format,
    license_is_clear,
    license_is_permissive,
    load_interpretability_map,
    resolve_license,
    rule_index,
)


def _match(signal_id: str, *, matched: bool = True) -> RuleMatch:
    return RuleMatch(
        form_id=sorted(accepted_form_ids(signal_id))[0],
        source="https://example.test/record/1",
        locator="metadata.native_field",
        matched=matched,
        observed_at="2026-07-17T00:00:00Z",
        sha256="a" * 64,
    )


def test_map_loads_all_25_rules_in_canonical_signal_order():
    document = load_interpretability_map()
    assert document["map"]["version"] == MAP_VERSION
    assert list(rule_index()) == [
        f"{bucket}{index}" for bucket in "SHARE" for index in range(1, 6)
    ]
    assert all(accepted_form_ids(signal_id) for signal_id in rule_index())


def test_any_of_positive_emits_existing_result_contract_receipt_shape():
    decision = decide("S1", [_match("S1")], observability="complete")
    assert decision.state == "present"
    receipt = decision.result_decision()["evidence"][0]
    assert set(receipt) == {
        "kind", "source", "locator", "observed_at", "sha256", "note"
    }
    assert receipt["locator"].startswith(decision.evidence[0].form_id + "#")
    assert receipt["note"].startswith("interpretability-map=1.0.0")


@pytest.mark.parametrize(
    ("observability", "expected_state"),
    [
        ("complete", "absent"),
        ("source_missing", "source_missing"),
        ("not_evaluable", "not_evaluable"),
        ("unsupported", "unsupported"),
        ("failed", "failed"),
    ],
)
def test_no_match_preserves_observability_semantics(observability, expected_state):
    decision = decide("S1", [_match("S1", matched=False)], observability=observability)
    assert decision == RuleDecision(expected_state)


def test_unknown_equivalence_form_fails_closed():
    match = RuleMatch(
        form_id="S1.fabricated.v1",
        source="https://example.test/record/1",
        locator="made-up",
        matched=True,
    )
    with pytest.raises(InterpretabilityContractError, match="not approved"):
        decide("S1", [match], observability="complete")


def test_evidence_bundle_is_canonical_deterministic_and_self_hashing():
    decisions = {signal_id: RuleDecision("unsupported") for signal_id in rule_index()}
    decisions["R1"] = decide("R1", [_match("R1")], observability="complete")
    first, payload, digest = build_evidence_bundle("record-1", decisions)
    second, second_payload, second_digest = build_evidence_bundle("record-1", decisions)
    assert first == second
    assert payload == second_payload
    assert digest == second_digest == hashlib.sha256(payload).hexdigest()
    assert json.loads(payload) == first
    assert first["signals"]["R1"]["evidence"][0]["form_id"] in accepted_form_ids("R1")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("<p>Short.</p>", False),
        ("no description " * 20, False),
        ("A substantive description of collection methods, variables, and reuse constraints. " * 3, True),
    ],
)
def test_description_quality_is_substantive_not_truthy(value, expected):
    assert description_is_substantive(value) is expected


@pytest.mark.parametrize(
    ("value", "clear", "permissive"),
    [
        ("CC-BY-4.0", True, True),
        ("https://creativecommons.org/licenses/by/4.0/", True, True),
        ("CC-BY-NC-4.0", True, False),
        ("cc-by-sa-2.5", True, True),
        ("mit-license", True, True),
        ("apache2.0", True, True),
        ("other-open", False, True),
        ("CC 0", True, True),
        ("All rights reserved", True, False),
        ("notspecified", False, False),
        ("custom terms", False, False),
    ],
)
def test_license_clarity_and_permissiveness_are_independent(value, clear, permissive):
    assert license_is_clear(value) is clear
    assert license_is_permissive(value) is permissive
    if clear:
        assert resolve_license(value) is not None


def test_open_format_classifier_handles_paths_and_compressed_double_extensions():
    assert has_open_data_format(["files/data.csv.gz"])
    assert has_open_data_format("subject-01/anat/image.nii.gz")
    assert not has_open_data_format(["workbook.xlsx", "archive.zip", "paper.pdf"])
    assert not has_open_data_format(["README.md", "metadata.json", "requirements.txt"])
    assert has_open_data_format('["data.csv", "README.md"]')
    assert has_open_data_format('["text/tab-separated-values"]')
    assert has_open_data_format('["http://publications.europa.eu/resource/authority/file-type/CSV"]')
    assert has_open_data_format('["image/tiff"]')


def test_positive_evidence_requires_a_uri_and_timezone_bound_observation():
    missing_time = RuleMatch(
        form_id="S1.place",
        source="https://example.test/record/1",
        locator="geographic",
        matched=True,
    )
    with pytest.raises(InterpretabilityContractError, match="observed_at"):
        decide("S1", [missing_time], observability="complete")

    relative_source = RuleMatch(
        form_id="S1.place",
        source="records/1",
        locator="geographic",
        matched=True,
        observed_at="2026-07-17T00:00:00Z",
    )
    with pytest.raises(InterpretabilityContractError, match="absolute URI"):
        decide("S1", [relative_source], observability="complete")


def test_rule_decision_enforces_positive_evidence_invariants():
    with pytest.raises(InterpretabilityContractError, match="require positive"):
        RuleDecision("present")
    with pytest.raises(InterpretabilityContractError, match="cannot carry"):
        RuleDecision("absent", (_match("S1"),))


@pytest.mark.parametrize(
    ("access", "embargo", "observed", "expected"),
    [
        ("open", None, "2026-07-17T00:00:00Z", True),
        ("embargoed", "2026-07-16", "2026-07-17T00:00:00Z", True),
        ("embargoed", "2026-07-18", "2026-07-17T00:00:00Z", False),
        ("restricted", None, "2026-07-17T00:00:00Z", False),
        ("unknown", None, "2026-07-17T00:00:00Z", None),
    ],
)
def test_embargo_classifier_is_snapshot_date_bound(access, embargo, observed, expected):
    assert embargo_is_inactive(
        access_status=access,
        embargo_date=embargo,
        observed_at=observed,
    ) is expected
