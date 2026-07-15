import copy
import hashlib
import json
from pathlib import Path

import pytest

import scoring.normalized_production_snapshot as snapshot_module
from scoring.normalized_production_snapshot import (
    OPEN_MAPPING_REGISTRY_PATH,
    OPEN_MAPPING_REGISTRY_SHA256,
    POLICY_PATH,
    POLICY_SHA256,
    PLEDGE_MAPPING_RECEIPT_PATH,
    PLEDGE_MAPPING_RECEIPT_SHA256,
    REPOSITORY_IDS,
    SOURCE_AUDIT_PATH,
    SOURCE_AUDIT_SHA256,
    SOURCE_SCHEMA_PATH,
    SOURCE_SCHEMA_SHA256,
    STATUS_CODES,
    NormalizedRecordError,
    adapter_identity,
    load_open_mapping_registry,
    load_source_audit,
    load_pledge_mapping_receipt,
    load_policy_manifest,
    not_evaluable_signals,
    score_normalized_record_compact,
    score_normalized_record,
    signal_masks,
    support_ceiling,
    supported_signals,
    validate_normalized_record,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "normalized_production_cases.json"
CASES = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
OPEN_MAPPING_FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "openaire_open_mapping_cases.json"
)
OPEN_MAPPING_CASES = json.loads(
    OPEN_MAPPING_FIXTURE_PATH.read_text(encoding="utf-8")
)
OPEN_MAPPING_REGISTRY = json.loads(
    OPEN_MAPPING_REGISTRY_PATH.read_text(encoding="utf-8")
)


def _states(result):
    return {signal["id"]: signal["state"] for signal in result["signals"]}


def test_source_and_policy_bytes_are_pinned():
    assert (
        hashlib.sha256(SOURCE_SCHEMA_PATH.read_bytes()).hexdigest()
        == SOURCE_SCHEMA_SHA256
    )
    assert hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest() == POLICY_SHA256
    assert hashlib.sha256(SOURCE_AUDIT_PATH.read_bytes()).hexdigest() == (
        SOURCE_AUDIT_SHA256
    )
    assert (
        hashlib.sha256(PLEDGE_MAPPING_RECEIPT_PATH.read_bytes()).hexdigest()
        == PLEDGE_MAPPING_RECEIPT_SHA256
    )
    assert hashlib.sha256(OPEN_MAPPING_REGISTRY_PATH.read_bytes()).hexdigest() == (
        OPEN_MAPPING_REGISTRY_SHA256
    )
    assert adapter_identity()["sha256"] == (
        "f9f2e23b6f98f5b782421756002fa3ecb8f3d9e3c7b2a40357d8ba4226f07604"
    )
    assert adapter_identity() == adapter_identity()


def test_exact_restored_repository_policy_set_and_ceilings():
    assert tuple(CASES) == REPOSITORY_IDS
    expected = {
        "clinicaltrials": (("A1", "E3"), 8),
        "dryad": (("H5", "A1", "A2", "A3", "A4", "E3"), 24),
        "edi": (("H5", "A1", "A2", "A3", "A4"), 20),
        "figshare": ((), 0),
        "geo": (("S4", "H1", "H5"), 12),
        "nasa": (("H5", "A1", "A2", "A3", "A4"), 20),
        "openaire": (("A1", "A2", "A3", "A4"), 16),
        "openneuro": (("A2", "A3", "R1", "E4"), 16),
        "osf": ((), 0),
        "sra": ((), 0),
        "zenodo": (("H5", "A1", "A2", "A3", "A4", "E3"), 24),
    }
    for repository_id, (signals, ceiling) in expected.items():
        assert supported_signals(repository_id) == signals
        assert support_ceiling(repository_id) == ceiling
        assert CASES[repository_id]["ceiling"] == ceiling


def test_frozen_pledge_mapping_receipt_matches_every_executable_policy():
    policy_by_id = {item["id"]: item for item in load_policy_manifest()["repositories"]}
    receipt = load_pledge_mapping_receipt()
    assert sum(len(item["not_evaluable"]) for item in receipt["repositories"]) == 45
    for mapping in receipt["repositories"]:
        policy = policy_by_id[mapping["id"]]
        assert policy["pledge_mapping_sha256"] == mapping["mapping_sha256"]
        assert policy["supported"] == mapping["supported"]
        assert policy["not_evaluable"] == mapping["not_evaluable"]
        assert policy["unsupported"] == mapping["unsupported"]


def test_source_audit_pins_transport_and_numeric_domain_preflight():
    audit = load_source_audit()
    assert audit["audit_contract"]["record_count"] == 76_402_788
    assert audit["streaming_transport_probe"]["required_transport"] == (
        "postgres-psql-row-to-json-text-jsonl-v1"
    )
    assert audit["numeric_domain_scan"] == {
        "negative_counts": {
            "citation_count": 0,
            "views": 0,
            "download_count": 0,
            "impulse": 0,
            "age": 58,
        },
        "non_finite_counts": {
            "influence": 0,
            "stewardship_score": 0,
            "harmonization_score": 0,
            "access_score": 0,
            "engagement_score": 0,
            "non_reuse_score": 0,
            "reuse_score": 0,
            "share_score": 0,
        },
    }


@pytest.mark.parametrize("repository_id", REPOSITORY_IDS)
def test_positive_fixture_reaches_only_the_declared_support_ceiling(repository_id):
    result, row = score_normalized_record(
        CASES[repository_id]["positive"], repository_id
    )
    assert result["record"]["repository_id"] == repository_id
    assert result["scoring"]["share_score"] == CASES[repository_id]["ceiling"]
    assert row["share_score"] == row["support_ceiling"]
    assert row["share_score"] <= 100
    assert len(result["signals"]) == 25
    assert all(signal["evidence"] for signal in result["signals"])
    if CASES[repository_id]["ceiling"]:
        assert row["status"] == STATUS_CODES["scored"]
    else:
        assert row["status"] == STATUS_CODES["unsupported"]


@pytest.mark.parametrize("repository_id", REPOSITORY_IDS)
def test_explicit_negative_fixture_never_exceeds_policy_ceiling(repository_id):
    result, row = score_normalized_record(
        CASES[repository_id]["negative"], repository_id
    )
    assert result["scoring"]["share_score"] <= support_ceiling(repository_id)
    states = _states(result)
    if repository_id in {
        "dryad",
        "edi",
        "geo",
        "nasa",
        "openaire",
        "openneuro",
        "zenodo",
    }:
        assert "absent" in states.values()
    if support_ceiling(repository_id) == 0:
        assert set(states.values()) == {"unsupported"}


@pytest.mark.parametrize("repository_id", REPOSITORY_IDS)
def test_missing_native_evidence_is_never_coerced_to_absent(repository_id):
    result, row = score_normalized_record(
        CASES[repository_id]["missing"], repository_id
    )
    states = _states(result)
    supported = set(supported_signals(repository_id))
    policy_not_evaluable = set(not_evaluable_signals(repository_id))
    assert all(states[signal_id] == "source_missing" for signal_id in supported)
    assert all(
        states[signal_id] == "not_evaluable" for signal_id in policy_not_evaluable
    )
    assert all(
        states[signal_id] == "unsupported"
        for signal_id in states
        if signal_id not in supported | policy_not_evaluable
    )
    assert "absent" not in states.values()
    assert result["scoring"]["share_score"] == 0
    if supported:
        assert row["status"] == STATUS_CODES["not_evaluable"]
        assert row["source_missing_mask"].bit_count() == len(supported)
        assert row["supported_mask"].bit_count() == (
            len(supported) + len(policy_not_evaluable)
        )
    else:
        assert row["status"] == STATUS_CODES["unsupported"]
        assert row["source_missing_mask"] == 0


@pytest.mark.parametrize("repository_id", REPOSITORY_IDS)
def test_malformed_fixture_is_rejected_per_repository(repository_id):
    with pytest.raises(NormalizedRecordError):
        score_normalized_record(CASES[repository_id]["malformed"], repository_id)


def test_nullable_production_metadata_does_not_make_a_row_ineligible():
    record = {
        "id": "nullable-row",
        "repository": "OpenNeuro",
        "doi": None,
        "pub_date": None,
        "title": None,
        "keywords": None,
    }
    assert validate_normalized_record(record) == record
    result, _ = score_normalized_record(record, "openneuro")
    assert result["record"]["id"] == "nullable-row"


def test_database_id_is_both_record_id_and_source_record_key():
    record = copy.deepcopy(CASES["zenodo"]["positive"])
    record["id"] = "database-cuid-123"
    record["doi"] = None
    result, row = score_normalized_record(record, "zenodo")
    assert result["record"]["id"] == "database-cuid-123"
    assert row["record_id"] == "database-cuid-123"
    assert row["source_record_key"] == "database-cuid-123"


def test_database_id_is_preserved_byte_for_byte_without_whitespace_normalization():
    record = copy.deepcopy(CASES["zenodo"]["positive"])
    record["id"] = " database-id-with-boundary-spaces "
    result, row = score_normalized_record(record, "zenodo")
    fast_row = score_normalized_record_compact(record, "zenodo")
    assert result["record"]["id"] == record["id"]
    assert row["record_id"] == record["id"]
    assert row["source_record_key"] == record["id"]
    assert fast_row["record_id"] == record["id"]
    assert fast_row["source_record_key"] == record["id"]


@pytest.mark.parametrize("repository_id", REPOSITORY_IDS)
@pytest.mark.parametrize("fixture_name", ("positive", "negative", "missing"))
def test_fast_bulk_path_matches_canonical_path(repository_id, fixture_name):
    record = CASES[repository_id][fixture_name]
    _, canonical_row = score_normalized_record(record, repository_id)
    fast_row = score_normalized_record_compact(record, repository_id)
    for field in (
        "record_id",
        "source_record_key",
        "repository_id",
        "rubric_version",
        "adapter_sha256",
        "status",
        "share_score",
        "support_ceiling",
        "stewardship_score",
        "harmonization_score",
        "access_score",
        "reusability_score",
        "engagement_score",
        "supported_mask",
        "evaluable_mask",
        "passed_mask",
        "source_missing_mask",
        "failed_mask",
        "reported_unscored",
    ):
        assert fast_row[field] == canonical_row[field]


def test_run_policy_must_match_exact_source_repository_label():
    with pytest.raises(NormalizedRecordError, match="does not match"):
        score_normalized_record(CASES["zenodo"]["positive"], "dryad")


def test_outcomes_are_reported_but_never_change_score_or_masks():
    high = copy.deepcopy(CASES["zenodo"]["positive"])
    low = copy.deepcopy(high)
    high.update(
        {"views": 999_999, "download_count": 888_888, "citation_count": 777_777}
    )
    low.update({"views": 0, "download_count": 0, "citation_count": 0})
    high_result, high_row = score_normalized_record(high, "zenodo")
    low_result, low_row = score_normalized_record(low, "zenodo")
    assert high_result["scoring"] == low_result["scoring"]
    assert signal_masks(high_result) == signal_masks(low_result)
    assert high_result["reported_unscored"]["views"] == 999_999
    assert low_result["reported_unscored"]["views"] == 0
    assert high_row["canonical_result_sha256"] != low_row["canonical_result_sha256"]


def test_negative_age_and_ignored_finite_fields_never_affect_scoring():
    baseline = copy.deepcopy(CASES["zenodo"]["positive"])
    ignored = copy.deepcopy(baseline)
    ignored.update(
        {
            "age": -58,
            "influence": 1.25,
            "impulse": 3,
            "stewardship_score": 99.0,
            "harmonization_score": 98.0,
            "access_score": 97.0,
            "engagement_score": 96.0,
            "non_reuse_score": 95.0,
            "reuse_score": 94.0,
            "share_score": 93.0,
        }
    )
    baseline_result, baseline_row = score_normalized_record(baseline, "zenodo")
    ignored_result, ignored_row = score_normalized_record(ignored, "zenodo")
    assert ignored_result == baseline_result
    assert ignored_row == baseline_row


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_unobserved_postgresql_nonfinite_float_strings_remain_fail_closed(token):
    record = copy.deepcopy(CASES["zenodo"]["positive"])
    record["influence"] = token
    with pytest.raises(NormalizedRecordError):
        score_normalized_record(record, "zenodo")


def test_geo_outcome_and_default_version_flag_do_not_score_e1_or_e4():
    result, _ = score_normalized_record(CASES["geo"]["positive"], "geo")
    states = _states(result)
    assert states["E1"] == "unsupported"
    assert states["E4"] == "unsupported"
    assert result["reported_unscored"]["citations"] == 99


def test_description_placeholders_fail_even_when_repeated_past_threshold():
    record = copy.deepcopy(CASES["nasa"]["positive"])
    record["description"] = "<p>" + ("N/A " * 40) + "</p>"
    result, _ = score_normalized_record(record, "nasa")
    assert _states(result)["H5"] == "absent"


def test_embargo_rule_requires_explicit_no_embargo_for_open_records():
    record = copy.deepcopy(CASES["zenodo"]["positive"])
    result, _ = score_normalized_record(record, "zenodo")
    assert _states(result)["A4"] == "present"

    record.pop("embargo_date")
    result, _ = score_normalized_record(record, "zenodo")
    assert _states(result)["A4"] == "source_missing"

    record["embargo_date"] = "2020-01-01"
    result, _ = score_normalized_record(record, "zenodo")
    assert _states(result)["A4"] == "not_evaluable"

    record["access_right"] = "closed"
    result, _ = score_normalized_record(record, "zenodo")
    assert _states(result)["A4"] == "absent"


def test_geo_subject_rule_uses_only_the_ordered_source_type_slot():
    record = copy.deepcopy(CASES["geo"]["positive"])
    record["keywords"] = [
        "Homo sapiens",
        "Other",
        "Expression profiling by high throughput sequencing",
    ]
    result, _ = score_normalized_record(record, "geo")
    assert _states(result)["S4"] == "absent"

    record["keywords"] = ["Homo sapiens"]
    result, _ = score_normalized_record(record, "geo")
    assert _states(result)["S4"] == "not_evaluable"


def test_public_access_and_us_public_domain_are_in_frozen_vocabularies():
    record = copy.deepcopy(CASES["nasa"]["positive"])
    record["access_right"] = "public access"
    record["license_tag"] = "us-pd"
    result, _ = score_normalized_record(record, "nasa")
    states = _states(result)
    assert states["A1"] == "present"
    assert states["A2"] == "present"
    assert states["A3"] == "present"
    assert states["A4"] == "present"


def test_openaire_open_mapping_registry_matches_the_audited_fixture():
    registry = load_open_mapping_registry()
    expected = OPEN_MAPPING_CASES["positive_registry"]
    assert expected["filename"] == OPEN_MAPPING_REGISTRY_PATH.name
    assert expected["sha256"] == OPEN_MAPPING_REGISTRY_SHA256
    assert len(registry["access_aliases"]) == expected["access_alias_count"]
    assert len(registry["license_aliases"]) == expected["license_alias_count"]
    assert sum(
        item["observed_records"] for item in registry["license_aliases"]
    ) == expected["license_observed_records"]
    assert (
        expected["license_observed_records"]
        - expected["preexisting_legacy_match_records"]
        == expected["newly_recognized_license_records"]
        == registry["registry_contract"]["newly_recognized_license_records"]
    )
    assert (
        expected["newly_recognized_license_records"]
        + registry["access_aliases"][0][
            "current_not_evaluable_records_rescued"
        ]
        == expected["current_not_evaluable_records_rescued"]
        == registry["registry_contract"][
            "projected_not_evaluable_records_rescued"
        ]
    )
    assert registry["registry_contract"]["match_mode"] == "normalized-exact-only"
    assert registry["registry_contract"]["governance_values_are_mappings"] is False


@pytest.mark.parametrize(
    "alias",
    OPEN_MAPPING_REGISTRY["license_aliases"],
    ids=[
        f"{index:02d}-{alias['scheme']}"
        for index, alias in enumerate(OPEN_MAPPING_REGISTRY["license_aliases"], 1)
    ],
)
def test_every_audited_openaire_license_alias_scores_through_public_api(alias):
    record = {
        "id": f"openaire-open-mapping-{alias['observed_records']}",
        "repository": "openaire",
        "license_tag": alias["source"],
    }
    result, row = score_normalized_record(record, "openaire")
    signals = {signal["id"]: signal for signal in result["signals"]}
    assert signals["A2"]["state"] == "present"
    assert signals["A3"]["state"] == (
        "present" if alias["classification"] == "permissive" else "absent"
    )
    assert alias["canonical_id"] in signals["A2"]["evidence"][0]["note"]
    assert alias["canonical_id"] in signals["A3"]["evidence"][0]["note"]
    assert signals["A1"]["state"] == "source_missing"
    assert signals["A4"]["state"] == "source_missing"
    assert row["status"] == STATUS_CODES["scored"]
    assert row["share_score"] == (
        8.0 if alias["classification"] == "permissive" else 4.0
    )


def test_openaire_embargo_alias_is_declared_but_not_inactive():
    record = {
        "id": "openaire-embargo-alias",
        "repository": "openaire",
        "access_right": "embargo",
    }
    result, row = score_normalized_record(record, "openaire")
    states = _states(result)
    assert states["A1"] == "present"
    assert states["A4"] == "absent"
    assert states["A2"] == "source_missing"
    assert states["A3"] == "source_missing"
    assert row["status"] == STATUS_CODES["scored"]
    assert row["share_score"] == 4.0


def test_exact_registry_normalization_changes_only_case_and_whitespace():
    record = {
        "id": "openaire-normalized-exact-alias",
        "repository": "openaire",
        "access_right": "  EMBARGO  ",
        "license_tag": "  CC   0  ",
    }
    result, _ = score_normalized_record(record, "openaire")
    states = _states(result)
    assert states["A1"] == "present"
    assert states["A2"] == "present"
    assert states["A3"] == "present"
    assert states["A4"] == "absent"


@pytest.mark.parametrize(
    "case",
    OPEN_MAPPING_CASES["license_near_misses"],
    ids=[case["scheme"] for case in OPEN_MAPPING_CASES["license_near_misses"]],
)
def test_openaire_license_near_misses_remain_not_evaluable(case):
    record = {
        "id": f"openaire-near-miss-{case['scheme']}",
        "repository": "openaire",
        "license_tag": case["value"],
    }
    result, row = score_normalized_record(record, "openaire")
    states = _states(result)
    assert states["A2"] == "not_evaluable"
    assert states["A3"] == "not_evaluable"
    assert row["status"] == STATUS_CODES["not_evaluable"]
    assert row["share_score"] == 0.0


@pytest.mark.parametrize("value", OPEN_MAPPING_CASES["access_near_misses"])
def test_openaire_access_near_misses_remain_not_evaluable(value):
    record = {
        "id": "openaire-access-near-miss",
        "repository": "openaire",
        "access_right": value,
    }
    result, row = score_normalized_record(record, "openaire")
    states = _states(result)
    assert states["A1"] == "not_evaluable"
    assert states["A4"] == "not_evaluable"
    assert row["status"] == STATUS_CODES["not_evaluable"]


@pytest.mark.parametrize(
    "excluded",
    OPEN_MAPPING_REGISTRY["excluded_license_values"],
    ids=[item["source"] for item in OPEN_MAPPING_REGISTRY["excluded_license_values"]],
)
def test_governance_and_rights_values_remain_not_evaluable(excluded):
    record = {
        "id": "openaire-governance-exclusion",
        "repository": "openaire",
        "license_tag": excluded["source"],
    }
    result, row = score_normalized_record(record, "openaire")
    states = _states(result)
    assert states["A2"] == "not_evaluable"
    assert states["A3"] == "not_evaluable"
    assert row["status"] == STATUS_CODES["not_evaluable"]


def test_registry_canonical_ids_are_not_implicit_extra_source_aliases():
    record = {
        "id": "openaire-canonical-id-not-source-alias",
        "repository": "openaire",
        "license_tag": "etalab-2.0",
    }
    result, _ = score_normalized_record(record, "openaire")
    assert _states(result)["A2"] == "not_evaluable"


def test_openaire_registry_does_not_change_other_repository_adapters(monkeypatch):
    def fail_if_registry_is_consulted():
        raise AssertionError("non-OpenAIRE adapter consulted the OpenAIRE registry")

    monkeypatch.setattr(
        snapshot_module,
        "_open_mapping_access_aliases",
        fail_if_registry_is_consulted,
    )
    monkeypatch.setattr(
        snapshot_module,
        "_open_mapping_license_aliases",
        fail_if_registry_is_consulted,
    )
    monkeypatch.setattr(
        snapshot_module,
        "_open_mapping_excluded_license_values",
        fail_if_registry_is_consulted,
    )
    record = copy.deepcopy(CASES["nasa"]["positive"])
    record["license_tag"] = "http://spdx.org/licenses/etalab-2.0.html#licensetext"
    result, _ = score_normalized_record(record, "nasa")
    states = _states(result)
    assert states["A2"] == "not_evaluable"
    assert states["A3"] == "not_evaluable"


def test_generic_file_booleans_do_not_create_zenodo_file_evidence():
    result, _ = score_normalized_record(CASES["zenodo"]["positive"], "zenodo")
    states = _states(result)
    assert all(
        states[signal_id] == "unsupported"
        for signal_id in ("R1", "R2", "R3", "R4", "R5")
    )


def test_openneuro_readme_false_is_not_evaluable_but_unversioned_id_is_absent():
    result, _ = score_normalized_record(CASES["openneuro"]["negative"], "openneuro")
    states = _states(result)
    assert states["R1"] == "not_evaluable"
    assert states["E4"] == "absent"


def test_openneuro_version_rule_rejects_non_openneuro_versioned_identifiers():
    record = copy.deepcopy(CASES["openneuro"]["positive"])
    record["doi"] = "10.9999/arbitrary.dataset.v1.0.0"
    result, _ = score_normalized_record(record, "openneuro")
    assert _states(result)["E4"] == "absent"


def test_mask_bit_order_is_s1_through_e5():
    result, row = score_normalized_record(CASES["geo"]["positive"], "geo")
    # Executable GEO signals are S4/H1/H5. Pledge-level non-evaluable signals
    # remain supported-but-not-evaluable in the backend masks.
    executable = (1 << 3) | (1 << 5) | (1 << 9)
    policy_not_evaluable = (
        (1 << 0) | (1 << 1) | (1 << 4) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13)
    )
    assert signal_masks(result) == {
        "supported_mask": executable | policy_not_evaluable,
        "evaluable_mask": executable,
        "passed_mask": executable,
        "source_missing_mask": 0,
        "failed_mask": 0,
    }
    assert row["supported_mask"] == executable | policy_not_evaluable
