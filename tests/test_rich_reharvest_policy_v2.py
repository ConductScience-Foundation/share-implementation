from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "contracts" / "rich-reharvest-policies-2.0.0.json"
POLICY_V1_PATH = ROOT / "contracts" / "rich-reharvest-policies-1.0.0.json"
MAP_PATH = ROOT / "contracts" / "share2-interpretability-map-1.0.0.json"
SIGNAL_IDS = tuple(f"{bucket}{index}" for bucket in "SHARE" for index in range(1, 6))
SIGNAL_SET = set(SIGNAL_IDS)
R_SIGNALS = {"R1", "R2", "R3", "R4", "R5"}
OUTCOME_FIELDS = {"views", "downloads", "citations", "derivatives", "mentions"}
EXPECTED_FILE_SHA256 = "fe5ee8fb02e06ed93ce8825e65f6ef7c60a51d93e968c644edb54e5949bdffe6"
EXPECTED_SEMANTIC_POLICY_SHA256 = "b651ac7542a0e6832f25f92ee3352f2da360465c38a52726d26b2452470ea931"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def semantic_policy_sha256(policy: dict) -> str:
    semantic_document = {
        key: value for key, value in policy.items() if key != "fingerprints"
    }
    payload = json.dumps(
        semantic_document,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def repositories_by_id(policy: dict) -> dict[str, dict]:
    return {
        repository["adapter_repository_id"]: repository
        for repository in policy["repositories"]
    }


def mapped_fields(repository: dict, signal_id: str) -> set[str]:
    return set(repository["field_map"][signal_id])


def mapped_forms(repository: dict, signal_id: str) -> set[str]:
    return {
        form_id
        for form_ids in repository["field_map"][signal_id].values()
        for form_id in form_ids
    }


def test_policy_file_and_semantic_identity_are_frozen():
    policy = load(POLICY_PATH)

    assert hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest() == EXPECTED_FILE_SHA256
    assert semantic_policy_sha256(policy) == EXPECTED_SEMANTIC_POLICY_SHA256
    assert policy["fingerprints"]["semantic_policy_sha256"] == (
        EXPECTED_SEMANTIC_POLICY_SHA256
    )


def test_policy_is_portable_and_bound_to_the_beta2_release_family():
    raw = POLICY_PATH.read_text(encoding="utf-8")
    policy = json.loads(raw)
    identity = policy["policy_contract"]

    assert identity["name"] == "sharescore-rich-reharvest-policies"
    assert identity["version"] == "2.0.0"
    assert identity["rubric_version"] == "2.0.0-beta.2"
    assert identity["implementation_version"] == "0.6.0"
    assert identity["score_release_version"] == "0.4.0"
    assert identity["interpretability_map"] == {
        "name": "share2-interpretability-map",
        "version": "1.0.0",
        "semantic_sha256": "e785a36d1bf74da4344850b307b0eb54728636010fe1ae862bab1b8f5109e142",
    }
    assert identity["evidence_sidecar"] == {
        "name": "share-score-evidence",
        "version": "1.0.0",
        "schema_sha256": "81f2a93d9326e7727f5e287d4097dfb8b6ccda1fc718a7e8bfe88e8b9b99325c",
    }
    assert identity["fixed_denominator"] == 25
    assert identity["points_per_present_signal"] == 4

    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]", raw)
    assert "/Users/" not in raw
    assert "/home/" not in raw
    assert not re.search(r"\b(?:TBD|TODO|pending-compose)\b", raw, re.IGNORECASE)


def test_eligibility_and_repository_identities_match_the_immutable_v1_contract():
    policy = load(POLICY_PATH)
    policy_v1 = load(POLICY_V1_PATH)
    expected = [
        (
            repository["database_label"],
            repository["adapter_repository_id"],
            repository["eligible_record_count"],
        )
        for repository in policy_v1["repositories"]
    ]
    observed = [
        (
            repository["database_label"],
            repository["adapter_repository_id"],
            repository["eligible_record_count"],
        )
        for repository in policy["repositories"]
    ]

    assert observed == expected
    assert len(observed) == policy["eligibility"]["repository_count"] == 11
    assert sum(count for _, _, count in observed) == 76_402_788
    assert policy["eligibility"]["record_count"] == 76_402_788
    assert policy["eligibility"]["identity_field"] == "production records.id"
    assert policy["eligibility"]["loader_rekeys_records"] is False


def test_each_repository_has_a_complete_25_signal_state_partition():
    policy = load(POLICY_PATH)
    completeness_states = set(policy["global_policy"]["source_completeness_states"])

    for repository in policy["repositories"]:
        supported = set(repository["supported_signals"])
        not_evaluable = set(repository["always_not_evaluable_signals"])
        unsupported = set(repository["unsupported_signals"])
        complete = set(repository["complete_signals"])

        assert not supported & not_evaluable
        assert not supported & unsupported
        assert not not_evaluable & unsupported
        assert supported | not_evaluable | unsupported == SIGNAL_SET
        assert complete <= supported
        assert repository["support_ceiling"] == 4 * len(supported)
        assert set(repository["field_map"]) == supported
        assert set(repository["rule_map"]) == supported
        assert repository["id_col"] in repository["columns"]

        completeness = repository["source_completeness"]
        assert set(completeness) == {"metadata", "files"}
        assert completeness["metadata"]["state"] in completeness_states
        assert completeness["files"]["state"] in completeness_states
        declared_complete = set(completeness["metadata"]["complete_signals"])
        declared_complete |= set(completeness["files"]["complete_signals"])
        assert declared_complete == complete
        assert repository["r_source_complete"] is (
            completeness["files"]["state"] == "complete"
        )

        native_fields = {
            field
            for mapping in repository["field_map"].values()
            for field in mapping
        }
        assert native_fields <= set(repository["columns"])
        assert not native_fields & OUTCOME_FIELDS
        assert not set(repository["columns"]) & OUTCOME_FIELDS

        for signal_id, rule_id in repository["rule_map"].items():
            assert rule_id == policy["detectors"][signal_id]


def test_every_native_field_maps_only_to_approved_interpretability_forms():
    policy = load(POLICY_PATH)
    interpretability_map = load(MAP_PATH)
    approved = {
        rule["signal_id"]: {form["id"] for form in rule["forms"]}
        for rule in interpretability_map["map"]["rules"]
    }

    assert set(approved) == SIGNAL_SET
    for repository in policy["repositories"]:
        supported = set(repository["supported_signals"])
        binary_signals = set(repository["binary_signals"])
        binary_forms = repository["binary_signal_form_map"]
        assert binary_signals <= supported
        assert set(binary_forms) == binary_signals

        if binary_signals:
            assert repository["decision_input"] == "audited_binary_decisions"
            assert repository["evidence_harvested"] is True
        else:
            assert repository["decision_input"] in {"raw_fields", "none"}

        for signal_id, mapping in repository["field_map"].items():
            assert mapping
            for field, form_ids in mapping.items():
                assert field
                assert form_ids
                assert set(form_ids) <= approved[signal_id]

        for signal_id, form_id in binary_forms.items():
            assert form_id in approved[signal_id]
            assert form_id in mapped_forms(repository, signal_id)


def test_sources_are_explicit_and_observation_times_are_utc_iso8601():
    policy = load(POLICY_PATH)
    for repository in policy["repositories"]:
        assert repository["source_uri"].startswith("https://")
        observed_at = repository["observed_at"]
        assert observed_at.endswith("Z")
        parsed = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
        assert parsed.utcoffset() is not None
        assert repository["source_profile"]
        assert repository["scorer_profile"]


def test_bare_authors_and_importer_presence_booleans_are_not_unsafe_proxies():
    repositories = repositories_by_id(load(POLICY_PATH))

    for repository in repositories.values():
        if "S3" not in repository["supported_signals"]:
            continue
        fields = {field.casefold() for field in mapped_fields(repository, "S3")}
        assert not fields & {"author", "authors", "creator", "creators", "has_contributors"}
        assert repository["rule_map"]["S3"] == "contributor-role-v1"
        assert mapped_forms(repository, "S3") <= {
            "S3.credit-role",
            "S3.role-label",
            "S3.contributor-type",
            "S3.named-steward",
        }

    assert "S3" in repositories["zenodo"]["always_not_evaluable_signals"]
    assert "authors" not in repositories["zenodo"]["columns"]
    assert "S3" in repositories["dryad"]["always_not_evaluable_signals"]
    assert "contributors" not in repositories["dryad"]["columns"]
    assert "S3" not in repositories["openaire"]["supported_signals"]
    assert "has_contributors" not in repositories["openaire"]["columns"]


def test_generic_relation_and_nullable_projection_fields_do_not_become_absence_proxies():
    repositories = repositories_by_id(load(POLICY_PATH))
    openaire = repositories["openaire"]
    zenodo = repositories["zenodo"]

    assert set(openaire["complete_signals"]) == {"S4"}
    assert {"A1", "A2", "A3", "A5"} <= set(openaire["supported_signals"])
    assert "E1" in zenodo["always_not_evaluable_signals"]
    assert "E1" not in zenodo["supported_signals"]
    assert "related_identifiers" not in zenodo["columns"]
    assert zenodo["field_map"]["E2"] == {
        "supplement_tie": ["E2.data-relation"]
    }


def test_geo_release_date_does_not_prove_temporal_context():
    geo = repositories_by_id(load(POLICY_PATH))["geo"]

    assert "S2" not in geo["supported_signals"]
    assert "S2" in geo["always_not_evaluable_signals"]
    assert "S2" not in geo["field_map"]
    assert not {
        "temporal",
        "pdat",
        "publication_date",
        "release_date",
        "submission_date",
        "metadata_created",
    } & {column.casefold() for column in geo["columns"]}


def test_h5_a1_a2_a3_and_a5_use_semantic_detectors_not_truthiness():
    repositories = repositories_by_id(load(POLICY_PATH))

    assert "H5" not in repositories["openaire"]["supported_signals"]
    assert "H5" in repositories["openaire"]["always_not_evaluable_signals"]
    assert "has_descriptions" not in repositories["openaire"]["columns"]

    for repository in repositories.values():
        supported = set(repository["supported_signals"])
        if "H5" in supported:
            assert repository["rule_map"]["H5"] == "substantive-description-v1"
            assert mapped_forms(repository, "H5") == {"H5.substantive-description"}
        if "A1" in supported:
            assert repository["rule_map"]["A1"] == "open-access-state-v1"
            assert mapped_forms(repository, "A1") <= {
                "A1.open-flag",
                "A1.data-endpoint",
                "A1.open-access-field",
                "A1.repository-policy",
            }
        if {"A2", "A3"} <= supported:
            assert repository["rule_map"]["A2"] == "license-clarity-v1"
            assert repository["rule_map"]["A3"] == "license-permissiveness-v1"
            assert repository["rule_map"]["A2"] != repository["rule_map"]["A3"]
        if "A5" in supported:
            assert repository["rule_map"]["A5"] == "open-data-format-v1"
            assert mapped_forms(repository, "A5") <= {
                "A5.open-data-file",
                "A5.declared-open-data-format",
                "A5.document-data-pdf",
            }


def test_r_support_requires_a_real_file_surface_and_respects_partial_coverage():
    repositories = repositories_by_id(load(POLICY_PATH))
    expected_r_supported = {
        "zenodo",
        "dryad",
        "edi",
        "geo",
        "nasa",
        "openneuro",
        "figshare",
        "osf",
    }
    observed_r_supported = {
        repository_id
        for repository_id, repository in repositories.items()
        if R_SIGNALS <= set(repository["supported_signals"])
    }
    assert observed_r_supported == expected_r_supported

    for repository_id, repository in repositories.items():
        supported = set(repository["supported_signals"])
        assert not (supported & R_SIGNALS) or R_SIGNALS <= supported
        if repository_id not in expected_r_supported:
            assert not supported & R_SIGNALS
            continue

        assert repository["evidence_harvested"] is True
        for signal_id in R_SIGNALS:
            fields = mapped_fields(repository, signal_id)
            if signal_id in repository["binary_signals"]:
                assert fields == {signal_id}
            else:
                assert fields == {"files"}

    complete_r_sources = {
        repository_id
        for repository_id, repository in repositories.items()
        if repository["r_source_complete"]
    }
    assert complete_r_sources == {"edi", "figshare", "geo", "nasa", "osf"}

    for repository_id in {"zenodo", "dryad", "openneuro"}:
        repository = repositories[repository_id]
        assert repository["source_completeness"]["files"]["state"] == "partial"
        assert not set(repository["complete_signals"]) & R_SIGNALS


def test_figshare_and_osf_use_audited_evidence_harvests():
    repositories = repositories_by_id(load(POLICY_PATH))
    figshare = repositories["figshare"]
    osf = repositories["osf"]

    assert figshare["source_profile"] == "figshare-api-v2-concept-evidence-v1"
    assert figshare["evidence_harvested"] is True
    assert figshare["source_evidence_manifest"] == "registry/figshare.pledge.json"
    assert set(figshare["binary_signals"]) == set(figshare["supported_signals"])
    assert R_SIGNALS <= set(figshare["supported_signals"])

    assert osf["source_profile"] == "osf-api-v2-concept-evidence-v1"
    assert osf["evidence_harvested"] is True
    assert osf["source_evidence_manifest"] == "registry/osf.pledge.json"
    assert set(osf["binary_signals"]) == set(osf["supported_signals"])
    assert R_SIGNALS <= set(osf["supported_signals"])


def test_missing_partial_r_evidence_is_source_missing_not_absent():
    policy = load(POLICY_PATH)
    global_policy = policy["global_policy"]

    assert global_policy["matched_supported_missing_field_state"] == "source_missing"
    assert global_policy["incomplete_source_no_observation_state"] == "source_missing"
    assert global_policy["complete_source_no_approved_form_state"] == "absent"
    assert global_policy["positive_evidence_requires_sidecar"] is True

    for repository in policy["repositories"]:
        if repository["source_completeness"]["files"]["state"] != "partial":
            continue
        assert not set(repository["complete_signals"]) & R_SIGNALS
